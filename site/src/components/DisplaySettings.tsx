import { useId } from "react";
import { Monitor, Moon, SlidersHorizontal, Sun } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { motionReduced, usePreferences, type TextSize, type Theme } from "@/lib/preferences";

/** Theme and accessibility settings, kept in this browser. */
export default function DisplaySettings() {
  const { prefs, update, reset } = usePreferences();
  const id = useId();

  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm" className="text-muted-foreground">
          <SlidersHorizontal aria-hidden="true" />
          Display
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80 space-y-4" aria-label="Display settings">
        <div>
          <h2 className="text-sm font-semibold">Display settings</h2>
          <p className="text-xs text-muted-foreground">Saved in this browser.</p>
        </div>

        <fieldset className="space-y-2">
          <legend className="mb-2 text-sm font-medium">Theme</legend>
          <ToggleGroup
            type="single"
            variant="outline"
            className="w-full"
            value={prefs.theme}
            onValueChange={(value) => value && update({ theme: value as Theme })}
          >
            <ToggleGroupItem value="light" className="flex-1 data-[state=on]:bg-primary data-[state=on]:text-primary-foreground"><Sun aria-hidden="true" />Light</ToggleGroupItem>
            <ToggleGroupItem value="dark" className="flex-1 data-[state=on]:bg-primary data-[state=on]:text-primary-foreground"><Moon aria-hidden="true" />Dark</ToggleGroupItem>
            <ToggleGroupItem value="system" className="flex-1 data-[state=on]:bg-primary data-[state=on]:text-primary-foreground"><Monitor aria-hidden="true" />System</ToggleGroupItem>
          </ToggleGroup>
        </fieldset>

        <fieldset className="space-y-2">
          <legend className="mb-2 text-sm font-medium">Text size</legend>
          <ToggleGroup
            type="single"
            variant="outline"
            className="w-full"
            value={prefs.textSize}
            onValueChange={(value) => value && update({ textSize: value as TextSize })}
          >
            <ToggleGroupItem value="default" className="flex-1 data-[state=on]:bg-primary data-[state=on]:text-primary-foreground">Default</ToggleGroupItem>
            <ToggleGroupItem value="large" className="flex-1 data-[state=on]:bg-primary data-[state=on]:text-primary-foreground">Large</ToggleGroupItem>
            <ToggleGroupItem value="larger" className="flex-1 data-[state=on]:bg-primary data-[state=on]:text-primary-foreground">Larger</ToggleGroupItem>
          </ToggleGroup>
        </fieldset>

        <Separator />

        <div className="flex items-start justify-between gap-4">
          <div>
            <Label htmlFor={`${id}-motion`}>Reduce motion</Label>
            <p id={`${id}-motion-hint`} className="mt-1 text-xs text-muted-foreground">
              {prefs.reduceMotion === null
                ? "Following your system setting. Replays start paused when on."
                : "Replays start paused and animations are turned off when on."}
            </p>
          </div>
          <Switch
            id={`${id}-motion`}
            aria-describedby={`${id}-motion-hint`}
            checked={motionReduced(prefs)}
            onCheckedChange={(checked) => update({ reduceMotion: checked })}
          />
        </div>

        <div className="flex items-start justify-between gap-4">
          <Label htmlFor={`${id}-links`}>Underline all links</Label>
          <Switch
            id={`${id}-links`}
            checked={prefs.underlineLinks}
            onCheckedChange={(checked) => update({ underlineLinks: checked })}
          />
        </div>

        <Separator />
        <div className="flex items-center justify-between">
          <a href="#/accessibility" className="text-xs underline underline-offset-4">About accessibility</a>
          <Button variant="outline" size="sm" onClick={reset}>Reset</Button>
        </div>
      </PopoverContent>
    </Popover>
  );
}
