"""Play inspection-only USD effects on the simulated time axis."""

from math import isfinite


EFFECTS_PATH = "/CraftBenchExtended/InspectionDynamics"
RENDER_RATE_HZ = 25.0


class InspectionEffectClock:
    @classmethod
    def bind(cls, stage, step_seconds):
        root = stage.GetPrimAtPath(EFFECTS_PATH)
        if not root:
            return None

        from pxr import Sdf, Usd

        tracks = []
        for effect in root.GetChildren():
            seconds = effect.GetAttribute("craftbench:loopSeconds").Get()
            timecodes = effect.GetAttribute("craftbench:timeCodesPerSecond")
            timeline_rate = timecodes.Get() if timecodes else 24.0
            if any(value is None or not isfinite(value) or value <= 0 for value in (seconds, timeline_rate)):
                raise ValueError(f"Invalid effect timing on {effect.GetPath()}.")
            frames = max(2, round(seconds * RENDER_RATE_HZ))
            attributes = [attr for prim in Usd.PrimRange(effect) for attr in prim.GetAttributes()
                          if len(attr.GetTimeSamples()) > 1]
            if not attributes:
                raise ValueError(f"Expected time-sampled visual attributes on {effect.GetPath()}.")
            times = [Usd.TimeCode(index * seconds * timeline_rate / frames) for index in range(frames)]
            values = [[attribute.Get(time) for attribute in attributes] for time in times]
            tracks.append((seconds, attributes, values))
        if not tracks:
            return None

        clock = cls()
        clock.stage, clock.step_seconds, clock.tracks = stage, step_seconds, tracks
        clock.session = stage.GetSessionLayer()
        clock.layer = Sdf.Layer.CreateAnonymous("craftbench-inspection-clock.usda")
        clock.session.subLayerPaths.insert(0, clock.layer.identifier)
        clock.frame_indices = None
        clock.advance(0)
        return clock

    def advance(self, tick):
        from pxr import Usd

        now = tick * self.step_seconds
        indices = [int((now % seconds) * len(values) / seconds + 1e-9) % len(values)
                   for seconds, _, values in self.tracks]
        if indices == self.frame_indices:
            return
        with Usd.EditContext(self.stage, self.layer):
            for (_, attributes, values), frame in zip(self.tracks, indices):
                for attribute, value in zip(attributes, values[frame]):
                    attribute.Set(value)
        self.frame_indices = indices

    def close(self):
        self.session.subLayerPaths.remove(self.layer.identifier)
