package main

import (
	"fmt"
	"io"

	"github.com/jitllm/jitllm/engine/device/gpu"
)

// printVRAM is where each device's memory went: the budget's categories, and
// what the driver holds beside them.
func printVRAM(w io.Writer, vs []gpu.VRAM) {
	const mib = 1 << 20
	for _, v := range vs {
		fmt.Fprintf(w, "vram %s: card %.0f MiB, driver free %.0f MiB, budget %.0f MiB, charged %.0f MiB, outside the ledger %.0f MiB\n",
			v.Device, float64(v.Total)/mib, float64(v.Free)/mib, float64(v.Limit)/mib, float64(v.Used)/mib, float64(v.Outside)/mib)
		fmt.Fprintf(w, "vram   free at open %.0f MiB, grown beyond the ledger since %.0f MiB\n", float64(v.FreeAtOpen)/mib, float64(v.Grown)/mib)
		if err := v.Over(); err != nil {
			fmt.Fprintf(w, "vram   WARNING: %v\n", err)
		}
		for _, l := range v.Charged {
			fmt.Fprintf(w, "vram   %-42s %9.1f MiB\n", l.Name, float64(l.Bytes)/mib)
		}
		fmt.Fprintf(w, "vram   history pool: %.1f MiB held by sequences, %.1f MiB spare pages; %d layer(s), %d positions a page, %d B a layer's page, narrowed %v\n",
			float64(v.KVHeld)/mib, float64(v.KVSpare)/mib, v.KVLayers, v.KVPage, v.KVPageBytes, v.KVTyped)
		fmt.Fprintf(w, "vram   formed parts: prompt arenas %.1f MiB, reserved for %d prompt row(s), %d step row(s)\n",
			float64(v.Arena)/mib, v.ReservedPrompt, v.ReservedStep)
		for _, l := range v.Forms {
			fmt.Fprintf(w, "vram     form %-60.60s %9.1f MiB\n", l.Name, float64(l.Bytes)/mib)
		}
		fmt.Fprintf(w, "vram   named lines sum %.1f MiB of %.1f MiB charged\n", float64(v.Listed)/mib, float64(v.Used)/mib)
		if v.ExpertSlots > 0 {
			fmt.Fprintf(w, "vram   expert page space: %d slot(s) of %d B for %d streamed expert page(s): %.1f%% resident\n",
				v.ExpertSlots, v.ExpertSlotBytes, v.ExpertPages, 100*float64(v.ExpertSlots)/float64(max(v.ExpertPages, 1)))
		}
	}
}
