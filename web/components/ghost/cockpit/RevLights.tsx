import { memo } from "react";
import { LED_OFF, ledState } from "@/lib/ghost/cockpit";

interface Props {
  rpm: number;
  rpmMax: number;
}

export const RevLights = memo(function RevLights({ rpm, rpmMax }: Props) {
  const leds = ledState(rpm, rpmMax);
  return (
    <div aria-hidden="true" className="flex justify-center gap-1">
      {leds.map((l, i) => (
        <span
          key={i}
          className="h-[13px] w-[13px]"
          style={{ background: l.on ? l.color : LED_OFF, boxShadow: l.on ? `0 0 8px ${l.color}` : "none" }}
        />
      ))}
    </div>
  );
});
