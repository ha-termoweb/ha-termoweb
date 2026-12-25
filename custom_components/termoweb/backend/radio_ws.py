"""Push client for the radio backend: answers heater traffic and keeps state fresh.

``RadioListener`` plays the part the cloud websocket clients play. It owns the
station duties a real TermoWeb gateway performs (clock sync on registration,
power grants, report confirmations, keepalive clock syncs) and turns heater
traffic and periodic status reads into ``NodeSettingsDelta`` updates.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Mapping
import contextlib
import logging
import time
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.util import dt as dt_util

from custom_components.termoweb.codecs.radio_codec import (
    prog_from_program,
    settings_from_power_record,
    settings_from_power_request,
    settings_from_status,
)
from custom_components.termoweb.const import (
    DOMAIN,
    signal_radio_network_heard,
    signal_radio_pairing_announcement,
    signal_radio_unknown_heater,
)
from custom_components.termoweb.domain.ids import NodeId, NodeType
from custom_components.termoweb.domain.state import NodeSettingsDelta
from custom_components.termoweb.inventory import Inventory

from .radio import protocol
from .radio.link import RadioLinkError, ReceivedFrame
from .radio.pairing import BROADCAST_ID, classify_announcement
from .radio_client import RadioClient, RadioCommandError, radio_addr
from .sanitize import mask_identifier
from .ws_client import _WSStatusMixin, forward_ws_sample_updates

_LOGGER = logging.getLogger(__name__)

GRANT_SETTLE_S = 90.0  # heating starts ~70-90 s after BF 01 (meter-verified)
REFRESH_INTERVAL_S = 120.0  # keepalive clock sync + status read; heaters need <=150 s
PAYLOAD_STALE_AFTER_S = 3 * REFRESH_INTERVAL_S
RECONNECT_BACKOFF_S = (5.0, 10.0, 30.0, 120.0, 300.0)

Sleep = Callable[[float], Awaitable[Any]]


class RadioListener(_WSStatusMixin):
    """Station duties and push updates for heaters behind the radio gateway."""

    def __init__(
        self,
        hass: HomeAssistant,
        *,
        entry_id: str,
        dev_id: str,
        client: RadioClient,
        coordinator: Any,
        inventory: Inventory,
        refresh_interval: float = REFRESH_INTERVAL_S,
        sleep: Sleep = asyncio.sleep,
        grant_settle_s: float = GRANT_SETTLE_S,
    ) -> None:
        """Store collaborators; nothing runs until start()."""

        self.hass = hass
        self.entry_id = entry_id
        self.dev_id = dev_id
        self._client = client
        self._coordinator = coordinator
        self._inventory = inventory
        self._refresh_interval = refresh_interval
        self._sleep = sleep
        self._grant_settle_s = grant_settle_s
        self._task: asyncio.Task[None] | None = None
        self._jobs: set[asyncio.Task[Any]] = set()
        self._remove_frame_listener: Callable[[], None] | None = None
        self._remove_disconnect_listener: Callable[[], None] | None = None
        self._backoff_idx = 0

    # --- lifecycle -----------------------------------------------------------

    def start(self) -> asyncio.Task[None]:
        """Start the background task (idempotent) and return it."""

        if self._task is not None and not self._task.done():
            return self._task
        _LOGGER.info("Radio listener starting for %s", mask_identifier(self.dev_id))
        self._task = asyncio.get_running_loop().create_task(
            self._run(), name=f"{DOMAIN}-radio-{self.dev_id}"
        )
        return self._task

    async def stop(self) -> None:
        """Cancel the task and pending replies, then close the gateway link."""

        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for job in list(self._jobs):
            job.cancel()
        if self._jobs:
            await asyncio.gather(*self._jobs, return_exceptions=True)
        self._detach()
        await self._client.async_close()
        self._update_status("stopped")
        _LOGGER.info("Radio listener stopped for %s", mask_identifier(self.dev_id))

    def _status_should_reset_health(self, status: str) -> bool:
        """Clear healthy tracking whenever the gateway is not connected."""

        return status in {"disconnected", "stopped"}

    # --- main loop -----------------------------------------------------------

    async def _run(self) -> None:
        """Connect, serve the gateway until it drops, back off and reconnect."""

        while True:
            try:
                link = await self._client.async_connect()
            except RadioLinkError as err:
                _LOGGER.info("Radio gateway connect failed: %s", err)
            else:
                self._backoff_idx = 0
                self._remove_frame_listener = link.add_listener(self._on_frame)
                self._remove_disconnect_listener = self._client.add_disconnect_listener(
                    self._on_disconnect
                )
                self._update_status("connected")
                try:
                    while self._client.connected:
                        await self._refresh_all()
                        await self._sleep(self._refresh_interval)
                finally:
                    self._detach()
            self._update_status("disconnected")
            await self._sleep(self._next_backoff())

    def _next_backoff(self) -> float:
        """Return the next reconnect delay."""

        delay = RECONNECT_BACKOFF_S[
            min(self._backoff_idx, len(RECONNECT_BACKOFF_S) - 1)
        ]
        self._backoff_idx += 1
        return delay

    def _detach(self) -> None:
        """Remove the frame and disconnect listeners from the link."""

        for remover in (self._remove_frame_listener, self._remove_disconnect_listener):
            if remover is not None:
                remover()
        self._remove_frame_listener = None
        self._remove_disconnect_listener = None

    def _on_disconnect(self) -> None:
        """Report the dropped gateway connection at once."""

        self._update_status("disconnected")

    def _heaters(self) -> list[tuple[str, str]]:
        """Return ``(node_type, addr)`` for every heater-like inventory node."""

        forward, _reverse = self._inventory.heater_address_map
        return [
            (node_type, addr) for node_type, addrs in forward.items() for addr in addrs
        ]

    def _node_type_for(self, addr: str) -> str | None:
        """Return the inventory node type for heater address ``addr``."""

        _forward, reverse = self._inventory.heater_address_map
        types = reverse.get(addr)
        if not types:
            return None
        return "htr" if "htr" in types else min(types)

    async def _refresh_all(self) -> None:
        """Keepalive clock sync and status read for each heater; then apply the power limit."""

        for node_type, addr in self._heaters():
            try:
                radio_id = radio_addr(addr)
            except ValueError as err:
                _LOGGER.error("Skipping heater with a bad radio address: %s", err)
                continue
            try:
                await self._refresh_heater(node_type, addr, radio_id)
            except Exception:
                # One heater's bug must not end the loop or starve the others.
                _LOGGER.exception(
                    "Radio refresh of heater %s failed unexpectedly", addr
                )
        try:
            await self._client.async_balance_power()
        except Exception:
            _LOGGER.exception("Radio power limit check failed unexpectedly")

    async def _refresh_heater(self, node_type: str, addr: str, radio_id: int) -> None:
        """Keepalive clock sync, status read and energy push for one heater."""

        try:
            await self._client.async_sync_clock(radio_id, registering=False)
        except (RadioLinkError, RadioCommandError) as err:
            _LOGGER.debug("Keepalive clock sync to heater %s failed: %s", addr, err)
        else:
            self._mark_ws_heartbeat(reason="keepalive")
        settings = await self._client.get_node_settings(self.dev_id, (node_type, addr))
        if settings:
            self._push(node_type, addr, settings)
        await self._push_energy(node_type, addr)

    # --- unsolicited heater frames ------------------------------------------

    def _on_frame(self, received: ReceivedFrame) -> None:
        """Dispatch a frame a heater sent to this station."""

        frame = received.frame
        link = self._client.link
        if link is None:
            return
        # A heater in pairing mode (any network, swept to any id): the entry's
        # pairing window decides whether it is answered.
        announcement = classify_announcement(link.dialect, frame)
        if announcement is not None:
            if not announcement.relayed:
                async_dispatcher_send(
                    self.hass,
                    signal_radio_pairing_announcement(self.entry_id),
                    announcement,
                )
            return
        if (
            frame.ok
            and not frame.is_ack
            and frame.network_id not in (None, link.network_id)
            and frame.src not in (None, BROADCAST_ID)
        ):
            # Another network: an entry still learning its heaters' network
            # adopts it; neighbouring installations reuse the same short ids.
            async_dispatcher_send(
                self.hass, signal_radio_network_heard(self.entry_id), frame.network_id
            )
            return
        if (
            not frame.ok
            or frame.is_ack
            # Neighbouring installations hand out the same short ids.
            or frame.network_id != link.network_id
            or frame.dst != link.station_id
            or frame.src is None
        ):
            return
        addr = str(frame.src)
        node_type = self._node_type_for(addr)
        if node_type is None:
            # A heater on our network that is not set up yet: let setup add it.
            _LOGGER.debug("Radio frame from unknown node %s", addr)
            async_dispatcher_send(
                self.hass, signal_radio_unknown_heater(self.entry_id), frame.src
            )
            return
        kind = protocol.classify_unsolicited(frame)
        # Dialect A can forward another heater's report. Acknowledge the last
        # hop but attribute the data to the first element in the path.
        if (
            link.dialect.name == "A"
            and kind in (protocol.Unsolicited.REPORT, protocol.Unsolicited.PROGRAM_REPORT)
            and frame.path
            and frame.path[0] != frame.src
        ):
            path = frame.path
            station = link.station_id
            origin = str(path[0])
            origin_type = self._node_type_for(origin)
            if (
                len(path) != 5
                or path[1] != frame.src
                or path[2:] != bytes([station]) * 3
                or path[0] in (0, station, BROADCAST_ID)
                or origin_type is None
            ):
                # Do not publish an ambiguous report under the relay's name.
                return
            addr, node_type = origin, origin_type
        payload = frame.payload
        if kind is protocol.Unsolicited.REGISTRATION:
            _LOGGER.info("Heater %s registered; sending clock sync", addr)
            self._spawn(self._client.async_sync_clock(frame.src, registering=True))
        elif kind is protocol.Unsolicited.POWER_REQUEST:
            self._spawn(self._grant_power(node_type, addr, frame.src))
            request = protocol.decode_power_request(payload)
            if request is not None and request.measured_power_w is not None:
                self._client.note_max_power(frame.src, request.measured_power_w)
                self._push(node_type, addr, settings_from_power_request(request))
        elif kind is protocol.Unsolicited.REPORT:
            self._spawn(self._client.async_send(frame.src, protocol.confirm_report()))
            record = protocol.decode_status(payload)
            if record is not None:
                self._push(node_type, addr, settings_from_status(record, dt_util.now()))
        elif kind is protocol.Unsolicited.PROGRAM_REPORT:
            self._spawn(self._client.async_send(frame.src, protocol.confirm_report()))
            program = protocol.decode_program(payload)
            prog = None if program is None else prog_from_program(program)
            if prog is not None:
                self._push(node_type, addr, {"prog": prog})

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        """Run a station reply in the background, logging its failure."""

        task = asyncio.get_running_loop().create_task(self._reply(coro))
        self._jobs.add(task)
        task.add_done_callback(self._jobs.discard)

    @staticmethod
    async def _reply(coro: Coroutine[Any, Any, Any]) -> None:
        """Await a station reply; a heater that misses it simply repeats."""

        try:
            await coro
        except (RadioLinkError, RadioCommandError) as err:
            _LOGGER.debug("Radio station reply failed: %s", err)
        except Exception:
            _LOGGER.exception("Radio station reply failed unexpectedly")

    async def _grant_power(self, node_type: str, addr: str, radio_id: int) -> None:
        """Acknowledge a power request, push the heating state, apply the power limit."""

        await self._client.async_send(radio_id, protocol.power_verdict())
        await asyncio.sleep(self._grant_settle_s)
        record = await self._client.read_power_record(radio_id)
        if record is not None:
            self._push(node_type, addr, settings_from_power_record(record))
            await self._push_energy(node_type, addr)
        await self._client.async_balance_power()

    async def _push_energy(self, node_type: str, addr: str) -> None:
        """Hand the heater's latest energy counter (read or estimated) to the energy sensors."""

        samples = await self._client.get_node_samples(
            self.dev_id, (node_type, addr), 0, 0
        )
        if samples:
            forward_ws_sample_updates(
                self.hass,
                self.entry_id,
                self.dev_id,
                {node_type: {addr: samples[-1]}},
                logger=_LOGGER,
                log_prefix="Radio",
            )

    def _push(self, node_type: str, addr: str, settings: Mapping[str, Any]) -> None:
        """Send one settings delta to the coordinator and mark the payload fresh."""

        delta = NodeSettingsDelta(NodeId(NodeType(node_type), addr), dict(settings))
        self._coordinator.handle_ws_deltas(self.dev_id, [delta])
        self._mark_ws_payload(timestamp=time.time(), stale_after=PAYLOAD_STALE_AFTER_S)
        if self._ws_health_tracker().status != "healthy":
            self._update_status("healthy")


__all__ = ["RadioListener"]
