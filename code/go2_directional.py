"""Model-facing direction and magnitude commands. Simulator and SDK2 keep signed velocities."""

from math import isfinite

NAMES = ("MoveForward", "MoveBackward")
INTERFACE = "directional-v1"


def _schema():
    def number(lo, hi, label):
        return dict(type="number", minimum=lo, maximum=hi, description=label)

    def side(axis):
        return dict(type="string", enum=["left", "right"], description=f"Body-relative {axis} direction.")

    fields = {
        "frame_id": dict(type="integer", minimum=0, maximum=100),
        "speed_m_s": number(0, 0.65, "Longitudinal speed in m/s. Use 0 for only strafing or turning."),
        "lateral": side("strafe"),
        "lateral_m_s": number(0, 0.35, "Sideways speed in m/s. For a positive speed also set lateral."),
        "turn": side("yaw"),
        "yaw_rad_s": number(0, 1, "Turn rate in rad/s. For a positive rate also set turn."),
        "duration_s": number(0.15, 2, "Command duration in seconds. Omit for 1 second."),
    }
    return dict(
        type="object", properties=fields, required=["frame_id", "speed_m_s"], additionalProperties=False
    )


def validate_direction(name, args):
    if name not in NAMES or not isinstance(args, dict):
        raise ValueError("Use MoveForward or MoveBackward with a JSON object.")
    schema = _schema()
    errors = []
    for field in schema["required"]:
        if field not in args:
            errors.append("Missing " + field)
    for field, value in args.items():
        spec = schema["properties"].get(field)
        if spec is None:
            errors.append(f"Remove unknown field {field}")
        elif spec["type"] == "string":
            if value not in spec["enum"]:
                errors.append(f"{field} must be left or right")
        elif (
            type(value) not in (int, float)
            or (type(value) is float and not isfinite(value))
            or (spec["type"] == "integer" and type(value) is not int)
            or not spec["minimum"] <= value <= spec["maximum"]
        ):
            errors.append(f"{field} must be a {spec['type']} in [{spec['minimum']}, {spec['maximum']}]")
    for direction, speed in (("lateral", "lateral_m_s"), ("turn", "yaw_rad_s")):
        if direction in args and speed not in args:
            errors.append(f"Specify {speed} with {direction} or omit both")
        if direction not in args and args.get(speed, 0) != 0:
            errors.append(f"Specify {direction} as left or right with {speed}")
    if errors:
        raise ValueError(". ".join(errors) + ". Use nonnegative magnitudes. Omit unused direction pairs.")


def to_sdk_move(name, args):
    validate_direction(name, args)

    def signed(field, reverse):
        value = args.get(field, 0)
        return 0 if value == 0 else -value if reverse else value

    result = dict(
        frame_id=args["frame_id"],
        vx=signed("speed_m_s", name == "MoveBackward"),
        vy=signed("lateral_m_s", args.get("lateral") == "right"),
        vyaw=signed("yaw_rad_s", args.get("turn") == "right"),
    )
    if "duration_s" in args:
        result["duration_s"] = args["duration_s"]
    return result


class DirectionalSDK2:
    def __init__(self, sdk2):
        self.native = sdk2
        self.actions = (set(sdk2.actions) - {"Move"}) | set(NAMES)
        self.queries = sdk2.queries
        self.tools = []
        for tool in sdk2.tools:
            if tool["name"] != "Move":
                self.tools.append(tool)
                continue
            for name in NAMES:
                direction = "forward" if name == NAMES[0] else "backward"
                self.tools.append(
                    dict(
                        name=name,
                        description=(
                            f"Move {direction} at speed_m_s (0..0.65) for duration_s (0.15..2, default 1). "
                            "Optionally combine lateral (left/right) with lateral_m_s (0..0.35) and "
                            "turn (left/right) with yaw_rad_s (0..1). Omit unused pairs. "
                            "All magnitudes are nonnegative. Set speed_m_s to 0 for pure strafe or rotation."
                        ),
                        inputSchema=_schema(),
                    )
                )
        self.schemas = {item["name"]: item["inputSchema"] for item in self.tools}
        self.instructions = (
            "Go2 EDU simulation. Use MoveForward for forward motion, MoveBackward to reverse. "
            "Use nonnegative speeds only. Directions are relative to the robot, even when reversing. "
            "For straight motion send only speed_m_s and optionally duration_s. "
            'For a right turn in place use MoveForward with {"speed_m_s":0,"turn":"right","yaw_rad_s":0.5}. '
            "One call can combine translation, strafe and turning. StopMove requests zero velocity. "
            "The feedback applied_velocity_command is the signed SDK command, in forward, left and left-yaw order. "
            "Do not copy signed speeds into tool arguments. "
        ) + sdk2.observation_instructions

    def observe(self):
        return self.native.observe()

    def invoke(self, name, args):
        if name in NAMES:
            result = self.native.invoke("Move", to_sdk_move(name, args))
            return dict(result, feedback=dict(result["feedback"], method=name))
        if name not in self.schemas:
            raise ValueError("Unavailable tool. Choose MoveForward or MoveBackward for motion.")
        return self.native.invoke(name, args)
