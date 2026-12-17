"""Static registry of the CGI commands the agent may read and set.

This module is pure: no I/O, no network. It describes every allowed command,
its fields, and the deterministic value ranges each field accepts, so the LLM
can never build a malformed write and validation is total and predictable.

Command families (three "scopes"):

* ``flat``  - a single set of fields, e.g. setodattr (enable).
* ``group`` - fields are grouped under a key:
    * by integer area  - setmdattr (area 1..8), setcoverattr (area 1..8)
    * by string label  - setsdaction (type snap/rec/timersnap),
                         setscheduleex (ename planrec/snap)

Reads are the same command with the ``get`` prefix and no parameters
(e.g. ``getmdattr``). GET responses use one of three shapes, handled in
``camera.py``: ``key="value"``, ``key[N]="value"``, or ``key['label']="value"``.
"""

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

# This camera's 4K frame. Coordinate/polygon/geometry bounds are resolved from
# these (the INSTAR reference expresses them as FRAME_MAX_SIZE_W / _H). Change
# these to match a different sensor resolution.
FRAME_WIDTH = 3840
FRAME_HEIGHT = 2160

# A valid INSTAR area number (1..8) and its upper bound of an area index.
AREA_MIN = 1
AREA_MAX = 8


# ---------------------------------------------------------------------------
# Field kinds
# ---------------------------------------------------------------------------

Kind = Literal[
    "toggle",      # "0" | "1"
    "integer",     # int within [min_value, max_value]
    "choice",      # one of `choices`
    "text",        # free text, length <= max_length
    "hex",         # 6 hex digits (e.g. a colour)
    "polygon",     # exactly 4 comma-separated ints, each within [0, max_value]
    "schedule",    # exactly 96 "P"/"N" characters (15-minute slots)
]


class FieldSpec(BaseModel):
    """One settable field of a command, with deterministic allowed values."""

    name: str
    description: str
    kind: Kind
    min_value: int | None = None
    max_value: int | None = None
    choices: tuple[str, ...] = ()
    max_length: int | None = None

    # -- human-readable bounds for errors/prompts -------------------------
    def bounds_text(self) -> str:
        if self.kind == "toggle":
            return "0 or 1"
        if self.kind == "choice":
            return " / ".join(self.choices)
        if self.kind == "integer":
            lo = self.min_value if self.min_value is not None else 0
            hi = self.max_value if self.max_value is not None else "∞"
            return f"{lo}..{hi}"
        if self.kind == "text":
            return f"up to {self.max_length or '?'} characters"
        if self.kind == "hex":
            return "6 hex digits, e.g. 000000"
        if self.kind == "polygon":
            hi = self.max_value if self.max_value is not None else "∞"
            return f"4 comma-separated ints, each 0..{hi}"
        if self.kind == "schedule":
            return 'exactly 96 characters of "P" (armed) / "N" (disarmed)'
        return ""

    # -- validation --------------------------------------------------------
    def validate(self, raw: Any) -> str:
        """Validate a proposed value and return its canonical string form.

        Raises ``ValueError`` with an actionable message on any problem.
        """
        if isinstance(raw, bool) or not isinstance(raw, (str, int)):
            raise ValueError(
                f"{self.name}: value must be a number or string "
                f"(allowed: {self.bounds_text()}), got {raw!r}"
            )
        if isinstance(raw, str) and not raw.strip():
            raise ValueError(f"{self.name}: value must not be empty")
        value = str(raw).strip()

        if self.kind == "toggle":
            if value not in {"0", "1"}:
                raise ValueError(f"{self.name}: must be 0 or 1, got {value!r}")
            return value

        if self.kind == "integer":
            try:
                number = int(value)
            except ValueError as exc:
                raise ValueError(
                    f"{self.name}: must be an integer "
                    f"({self.bounds_text()}), got {value!r}"
                ) from exc
            low = self.min_value if self.min_value is not None else number
            high = self.max_value if self.max_value is not None else number
            if number < low or number > high:
                raise ValueError(f"{self.name}: must be {self.bounds_text()}, got {value!r}")
            return str(number)

        if self.kind == "choice":
            if value not in self.choices:
                raise ValueError(f"{self.name}: must be one of {self.bounds_text()}, got {value!r}")
            return value

        if self.kind == "text":
            if self.max_length is not None and len(value) > self.max_length:
                raise ValueError(
                    f"{self.name}: must be {self.bounds_text()}, got {value!r}"
                )
            return value

        if self.kind == "hex":
            if not re.fullmatch(r"[0-9a-fA-F]{6}", value):
                raise ValueError(
                    f"{self.name}: must be 6 hex digits (e.g. 000000), got {value!r}"
                )
            return value.lower()

        if self.kind == "polygon":
            parts = [p.strip() for p in value.split(",")]
            if len(parts) != 4:
                raise ValueError(f"{self.name}: needs exactly 4 comma-separated ints, got {value!r}")
            hi = self.max_value if self.max_value is not None else 10**9
            coords: list[str] = []
            for part in parts:
                try:
                    coord = int(part)
                except ValueError as exc:
                    raise ValueError(
                        f"{self.name}: needs exactly 4 comma-separated ints, got {value!r}"
                    ) from exc
                if coord < 0 or coord > hi:
                    raise ValueError(f"{self.name}: coordinate out of range 0..{hi}: {coord!r}")
                coords.append(str(coord))
            return ",".join(coords)

        if self.kind == "schedule":
            if not re.fullmatch(r"[PN]{96}", value):
                raise ValueError(
                    f"{self.name}: must be exactly 96 'P'/'N' characters, "
                    f"got a value of length {len(value)}"
                )
            return value

        raise ValueError(f"{self.name}: unknown field kind {self.kind!r}")  # pragma: no cover


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------


class CameraCommand(BaseModel):
    """A single allowed CGI command (its set + get forms)."""

    id: str = Field(description="Stable id used in plans and the prompt, e.g. 'mdattr'")
    description: str
    scope: Literal["flat", "group"] = "flat"
    # Present only for group-scoped commands.
    key_field: str | None = Field(
        default=None, description="'area' (int), 'type', or 'ename' (string labels)"
    )
    key_choices: tuple[str, ...] = ()
    key_min: int | None = None
    key_max: int | None = None
    fields: tuple[FieldSpec, ...]

    @property
    def set_cgi(self) -> str:
        return f"set{self.id}"

    @property
    def get_cgi(self) -> str:
        return f"get{self.id}"

    def field_map(self) -> dict[str, FieldSpec]:
        return {f.name: f for f in self.fields}

    def validate_key(self, raw: Any) -> str:
        """Validate + normalize the group key (area number or section label)."""
        if self.scope != "group" or self.key_field is None:
            raise ValueError(f"{self.id}: is not a group command, no key expected")
        if isinstance(raw, bool) or not isinstance(raw, (str, int)):
            raise ValueError(f"{self.id}.{self.key_field}: got {raw!r}")
        value = str(raw).strip()
        if value in self.key_choices:
            return value
        try:
            number = int(value)
        except ValueError:
            allowed = (
                " / ".join(self.key_choices)
                if self.key_choices
                else f"{self.key_min}..{self.key_max}"
            )
            raise ValueError(
                f"{self.id}.{self.key_field}: must be {allowed}, got {value!r}"
            ) from None
        low = self.key_min if self.key_min is not None else number
        high = self.key_max if self.key_max is not None else number
        if number < low or number > high:
            raise ValueError(
                f"{self.id}.{self.key_field}: must be {low}..{high}, got {value!r}"
            )
        return str(number)

    def validate_params(self, params: Any) -> dict[str, str]:
        """Validate a mapping of field->value and return canonical strings."""
        if not isinstance(params, dict) or not params:
            known = ", ".join(f.name for f in self.fields)
            raise ValueError(f"{self.id}: need at least one param (allowed: {known})")
        known = self.field_map()
        unknown = set(params) - set(known)
        if unknown:
            raise ValueError(
                f"{self.id}: unsupported field(s): {', '.join(sorted(unknown))}. "
                f"Allowed: {', '.join(known)}"
            )
        clean: dict[str, str] = {}
        for field, value in params.items():
            clean[field] = known[field].validate(value)
        return dict(sorted(clean.items()))

    def brief(self) -> str:
        """One-line-per-command rendering for the system prompt / tool docs."""
        lines = [
            f"- {self.id} (set: {self.set_cgi}, get: {self.get_cgi}) - {self.description}"
        ]
        if self.scope == "group" and self.key_field:
            if self.key_choices:
                key_desc = " / ".join(self.key_choices)
            else:
                key_desc = f"{self.key_min or 0}..{self.key_max or '?'}"
            lines.append(f"    key: {self.key_field} = {key_desc}")
        for field in self.fields:
            lines.append(f"    {field.name} [{field.bounds_text()}]: {field.description}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers to build field specs compactly
# ---------------------------------------------------------------------------


def _toggle(name: str, description: str) -> FieldSpec:
    return FieldSpec(name=name, description=description, kind="toggle")


def _int(name: str, description: str, lo: int, hi: int) -> FieldSpec:
    return FieldSpec(name=name, description=description, kind="integer", min_value=lo, max_value=hi)


def _choice(name: str, description: str, *choices: str) -> FieldSpec:
    return FieldSpec(name=name, description=description, kind="choice", choices=choices)


def _hex(name: str, description: str) -> FieldSpec:
    return FieldSpec(name=name, description=description, kind="hex")


def _poly(name: str, description: str, hi: int) -> FieldSpec:
    return FieldSpec(name=name, description=description, kind="polygon", max_value=hi)


def _sched(name: str, description: str) -> FieldSpec:
    return FieldSpec(name=name, description=description, kind="schedule")


# ---------------------------------------------------------------------------
# The registry (the ~20 commands to support)
# ---------------------------------------------------------------------------

COMMANDS: tuple[CameraCommand, ...] = (
    CameraCommand(
        id="alarmattr",
        description="Master alarm settings: arm state and object/PIR linking.",
        fields=(
            _toggle("armed", "Arm or completely disable the alarm."),
            _toggle("linkperson", "Link alarm with person detection (AND)."),
            _toggle("linkvehicle", "Link alarm with vehicle detection (AND)."),
            _toggle("linkanimal", "Link alarm with animal detection (AND)."),
            _toggle("linkpir", "Link alarm with the PIR sensor (AND)."),
            _int("linkpirareas", "PIR areas to link: 0 = all, or a specific area.", 0, 15),
        ),
    ),
    CameraCommand(
        id="odattr",
        description="Enable or disable Object Detection (person/vehicle/animal).",
        fields=(_toggle("enable", "Enable / disable Object Detection."),),
    ),
    CameraCommand(
        id="maaction",
        description="Motion-alarm Email action: enable and cooldown interval.",
        fields=(
            _toggle("enable", "Activate alarm Email notifications."),
            _choice("interval", "Cooldown between Emails (seconds).", "15", "30", "45", "60"),
        ),
    ),
    CameraCommand(
        id="sdaction",
        description="Alarm-to-SD action, per recording type.",
        scope="group",
        key_field="type",
        key_choices=("snap", "rec", "timersnap"),
        fields=(
            _toggle("enable", "Activate alarm recording to SD for this type."),
            _int("interval", "Cooldown / recording interval in seconds (0 for 'rec').", 0, 3600),
        ),
    ),
    CameraCommand(
        id="ftpaction",
        description="Alarm-to-FTP action, per recording type.",
        scope="group",
        key_field="type",
        key_choices=("snap", "rec", "timersnap"),
        fields=(
            _toggle("enable", "Activate alarm recording to FTP for this type."),
            _int("interval", "Cooldown / recording interval in seconds (0 for 'rec').", 0, 3600),
        ),
    ),
    CameraCommand(
        id="audioaction",
        description="Alarm tone (speaker / line-out) action settings.",
        fields=(
            _toggle("enable", "Play an alarm tone on the speaker / line-out."),
            _int("interval", "Alarm cooldown in seconds.", 5, 60),
            _int("duration", "Alarm tone duration; 0 plays the file once in full.", 0, 60),
        ),
    ),
    CameraCommand(
        id="audioalarmattr",
        description="Audio (sound) alarm detection settings.",
        fields=(
            _toggle("enable", "Enable / disable Audio Detection."),
            _int("threshold", "Detection sensitivity (higher = more sensitive).", 1, 10),
            _int("duration", "Minimum noise duration in 0.1s steps to trigger.", 1, 100),
        ),
    ),
    CameraCommand(
        id="ioattr",
        description="Alarm input (IO) settings.",
        fields=(
            _toggle("enable", "Enable / disable the alarm input."),
            _toggle("idle", "Circuit type: 0 = normally closed (NC), 1 = normally open (NO)."),
        ),
    ),
    CameraCommand(
        id="relayaction",
        description="Alarm relay output settings.",
        fields=(
            _toggle("enable", "Activate the alarm relay output."),
            _int("interval", "Keep the relay active for N seconds (field name on this device).", 5, 600),
            _toggle("idle", "Relay type: 0 = NC, 1 = NO."),
        ),
    ),
    CameraCommand(
        id="pirattr",
        description="PIR motion sensor settings.",
        fields=(_toggle("enable", "Enable / disable the PIR sensor."),),
    ),
    CameraCommand(
        id="alarmsnapattr",
        description="Alarm snapshot resolution.",
        fields=(
            _choice(
                "resolution",
                "Snapshot resolution channel: 11 = full, 12/13 = reduced.",
                "11", "12", "13",
            ),
        ),
    ),
    CameraCommand(
        id="sdactionattr",
        description="Number of snapshots stored to SD per alarm event.",
        fields=(_int("snapcount", "Snapshots per alarm event.", 1, 10),),
    ),
    CameraCommand(
        id="ftpactionattr",
        description="Number of snapshots uploaded to FTP per alarm event.",
        fields=(_int("snapcount", "Snapshots per alarm event.", 1, 10),),
    ),
    CameraCommand(
        id="maactionattr",
        description="Number of snapshots attached to the alarm Email.",
        fields=(_int("snapcount", "Snapshots attached to the Email.", 0, 10),),
    ),
    CameraCommand(
        id="alarmrecattr",
        description="Alarm recording: length, pre-roll, and resolution.",
        fields=(
            _choice("time", "Alert recording length in seconds.", "15", "30", "45", "60"),
            _int("pre", "Pre-recording seconds before the trigger.", 0, 30),
            _choice(
                "resolution",
                "Recording resolution: 11 = full, 12/13 = reduced.",
                "11", "12", "13",
            ),
        ),
    ),
    CameraCommand(
        id="coverattr",
        description="Privacy masks (black-out areas) on a 1..8 grid.",
        scope="group",
        key_field="area",
        key_min=AREA_MIN,
        key_max=AREA_MAX,
        fields=(
            _toggle("enable", "Display the mask (1) or hide it (0)."),
            _toggle("rect", "1 = rectangle x/y/w/h, 0 = polygon corners x1..y4."),
            _int("x", "Rectangle origin X (pixels).", 0, FRAME_WIDTH),
            _int("y", "Rectangle origin Y (pixels).", 0, FRAME_HEIGHT),
            _int("w", "Rectangle width (pixels).", 1, FRAME_WIDTH),
            _int("h", "Rectangle height (pixels).", 1, FRAME_HEIGHT),
            _int("x1", "Corner 1 X.", 0, FRAME_WIDTH - 1),
            _int("y1", "Corner 1 Y.", 0, FRAME_HEIGHT - 1),
            _int("x2", "Corner 2 X.", 0, FRAME_WIDTH - 1),
            _int("y2", "Corner 2 Y.", 0, FRAME_HEIGHT - 1),
            _int("x3", "Corner 3 X.", 0, FRAME_WIDTH - 1),
            _int("y3", "Corner 3 Y.", 0, FRAME_HEIGHT - 1),
            _int("x4", "Corner 4 X.", 0, FRAME_WIDTH - 1),
            _int("y4", "Corner 4 Y.", 0, FRAME_HEIGHT - 1),
            _hex("color", "Mask fill colour."),
        ),
    ),
    CameraCommand(
        id="mdattr",
        description="Motion-detection alarm areas on a 1..8 grid.",
        scope="group",
        key_field="area",
        key_min=AREA_MIN,
        key_max=AREA_MAX,
        fields=(
            _toggle("enable", "Arm / disarm this motion area."),
            _toggle("rect", "1 = rectangle x/y/w/h, 0 = polygon polyX/polyY."),
            _int("s", "Detection sensitivity.", 1, 100),
            _int("x", "Area origin X offset.", 0, FRAME_WIDTH - 101),
            _int("y", "Area origin Y offset.", 0, FRAME_HEIGHT - 101),
            _int("w", "Area width (pixels).", 100, FRAME_WIDTH),
            _int("h", "Area height (pixels).", 100, FRAME_HEIGHT),
            _poly("polyX", "Polygon X coordinates (4 corners).", FRAME_WIDTH - 1),
            _poly("polyY", "Polygon Y coordinates (4 corners).", FRAME_HEIGHT - 1),
            FieldSpec(name="name", description="Optional area name.", kind="text", max_length=32),
        ),
    ),
    CameraCommand(
        id="planrecattr",
        description="Planned (scheduled) SD recording settings.",
        fields=(
            _toggle("enable", "Enable planned SD recording."),
            _int("chn", "Video channel to record (11-13).", 11, 13),
            _int("duration", "Recording length in seconds.", 15, 600),
        ),
    ),
    CameraCommand(
        id="scheduleex",
        description="Weekly schedule for a named alarm (enable/disable by 15-minute slot).",
        scope="group",
        key_field="ename",
        key_choices=("planrec", "snap"),
        fields=tuple(
            _sched(f"week{d}", f"Weekday {'Sun Mon Tue Wed Thu Fri Sat'.split()[d]}: 96 P/N slots.")
            for d in range(7)
        ),
    ),
    CameraCommand(
        id="matimersnap",
        description="Scheduled (timed) motion snapshot Email settings.",
        fields=(
            _toggle("enable", "Enable scheduled snapshot Email."),
            _int("interval", "Cooldown interval between snapshots (seconds).", 60, 86400),
        ),
    ),
)


COMMANDS_BY_ID: dict[str, CameraCommand] = {cmd.id: cmd for cmd in COMMANDS}

# Command ids the LLM may PROPOSE (all registered commands are writable) and the
# ids it may INQUIRE (reads). Here both cover the whole registry.
WRITABLE_IDS: tuple[str, ...] = tuple(cmd.id for cmd in COMMANDS)
READABLE_IDS: tuple[str, ...] = tuple(cmd.id for cmd in COMMANDS)

# A single plan may bundle several changes (e.g. 8 motion areas, or a mix of
# commands). Cap it so one bad batch can't balloon.
MAX_CHANGES_PER_PLAN = 16


def validate_changes(changes: Any) -> list[dict[str, Any]]:
    """Validate a raw plan of proposed changes and return normalized dicts.

    Each raw change is ``{"command_id": id, "key"?: k, "params": {field: val}}``.
    Group-scoped commands require a valid ``key`` (area number or section
    label); flat commands must not carry one. A command may appear once per
    key (flat commands once total) per plan — bundle all of a command's
    fields into that single entry's ``params``.

    Raises ``ValueError`` with an actionable message on any problem.
    """
    if not isinstance(changes, list) or not changes:
        raise ValueError("Plan must be a non-empty JSON array of changes")
    if len(changes) > MAX_CHANGES_PER_PLAN:
        raise ValueError(f"A plan may contain at most {MAX_CHANGES_PER_PLAN} changes")

    validated: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()

    for index, change in enumerate(changes, start=1):
        if not isinstance(change, dict):
            raise ValueError(f"Change {index} must be a JSON object")

        command_id = change.get("command_id")
        command = COMMANDS_BY_ID.get(command_id) if isinstance(command_id, str) else None
        if command is None:
            raise ValueError(
                f"Write command not allowed: {command_id!r}. "
                f"Allowed: {', '.join(sorted(COMMANDS_BY_ID))}"
            )

        raw_key = change.get("key")
        key: str | None = None
        if command.scope == "group":
            if raw_key is None:
                raise ValueError(
                    f"Change {index} ({command_id}): missing required key "
                    f"'{command.key_field}'"
                )
            key = command.validate_key(raw_key)
            pair = (command_id, key)
            if pair in seen:
                raise ValueError(
                    f"Change {index}: duplicate change for {command_id} "
                    f"{command.key_field}={key} - put all fields for that key "
                    f"into one entry's \"params\""
                )
            seen.add(pair)
        else:
            if raw_key is not None:
                raise ValueError(
                    f"Change {index} ({command_id}): is a flat command and takes no key"
                )
            if (command_id, None) in seen:
                raise ValueError(
                    f"Change {index}: duplicate change for {command_id} - put all "
                    f"its fields into one entry's \"params\""
                )
            seen.add((command_id, None))

        params = command.validate_params(change.get("params"))

        validated.append({"command_id": command_id, "key": key, "params": params})

    return validated


def command_reference() -> str:
    """Render the full command list for the system prompt / tool docs."""
    return "\n".join(cmd.brief() for cmd in COMMANDS)


def format_change_lines(changes: list[dict[str, Any]]) -> list[str]:
    """Render a pending plan as human-readable lines for the approval UI.

    Each line names the command (and its group key, when applicable) plus the
    exact field values that would be written, e.g.
    ``- mdattr/area=1: enable=1, s=85``.
    """
    lines: list[str] = []
    for change in changes or []:
        if not isinstance(change, dict):
            lines.append(f"- {change!r}")
            continue
        command_id = change.get("command_id", "?")
        key = change.get("key")
        command = COMMANDS_BY_ID.get(command_id)
        key_name = (
            command.key_field
            if command is not None and command.scope == "group"
            else None
        )
        if key_name and key is not None:
            prefix = f"{command_id}/{key_name}={key}"
        else:
            prefix = command_id
        params = change.get("params") or {}
        fields = ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
        lines.append(f"- {prefix}: {fields}" if fields else f"- {prefix}: (no fields)")
    return lines


__all__ = [
    "AREA_MAX",
    "AREA_MIN",
    "COMMANDS",
    "COMMANDS_BY_ID",
    "CameraCommand",
    "FieldSpec",
    "FRAME_HEIGHT",
    "FRAME_WIDTH",
    "MAX_CHANGES_PER_PLAN",
    "READABLE_IDS",
    "WRITABLE_IDS",
    "command_reference",
    "format_change_lines",
    "validate_changes",
]
