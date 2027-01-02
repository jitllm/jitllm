package engine

import (
	"fmt"
	"image"
	"image/color"
	"maps"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestPictureEntryProfile decomposes a warm picture encode with every block
// on the CPU: the encode's time, then each kernel of the picture's entry,
// bands and head by its time a picture. A measurement:
// JITLLM_PICPROF_MODEL names a container with a picture input,
// JITLLM_PICPROF_W and JITLLM_PICPROF_H the picture (640x480), and
// JITLLM_PICPROF_CARD a card to place the picture's blocks on.
func TestPictureEntryProfile(t *testing.T) {
	path := os.Getenv("JITLLM_PICPROF_MODEL")
	if path == "" {
		t.Skip("a measurement: JITLLM_PICPROF_MODEL names the container")
	}
	w, h := envInt("JITLLM_PICPROF_W", 640), envInt("JITLLM_PICPROF_H", 480)
	m, err := model.Open(testmodels.Resolve(path))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	s := testInstance(t, m, 256, WithProfile(true))
	defer s.Close()
	where := "the CPU"
	if dev := os.Getenv("JITLLM_PICPROF_CARD"); dev != "" {
		g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			noDevice(t, dev, err)
		}
		defer g.Close()
		nb := len(pixelGraphs(m).Blocks)
		if err := placeRangeOn(s, jlm.FrontInputPixels, g, devName(dev), nb); err != nil {
			t.Fatal(err)
		}
		if n := rangeOn(s, inputOf(s, jlm.FrontInputPixels)); n != nb {
			t.Fatalf("%d of the picture's %d blocks placed on %s: %s", n, nb, dev, g.Err())
		}
		where = fmt.Sprintf("%s, the picture's %d blocks on %s", where, nb, dev)
	}
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetNRGBA(x, y, color.NRGBA{uint8(x * 255 / w), uint8(y * 255 / h), uint8((x + y) & 255), 255})
		}
	}
	e := &inputEncoder{s: s}
	for range 2 {
		if _, _, err := e.picture(img); err != nil {
			t.Fatal(err)
		}
	}
	tr := inputOf(s, jlm.FrontInputPixels)
	st, ok := tr.cpuRows.(*cpudev.RowParts)
	if !ok {
		t.Fatal("the picture's parts are not on the CPU")
	}
	var forms []*cpudev.Form
	for _, m := range append(slices.Clone(tr.entryAt), tr.bandAt...) {
		for _, k := range slices.Sorted(maps.Keys(m)) {
			forms = append(forms, st.Form(m[k]))
		}
	}
	for _, k := range headAndTaps(tr) {
		forms = append(forms, st.Form(k))
	}
	for _, f := range forms {
		f.ResetProfile()
	}
	const n = 3
	t0 := time.Now()
	for range n {
		if _, _, err := e.picture(img); err != nil {
			t.Fatal(err)
		}
	}
	per := time.Since(t0) / n
	type row struct {
		form  int
		p     cpudev.Profile
		share float64
	}
	var rows []row
	byForm := make([]int64, len(forms))
	for i, f := range forms {
		for j := range f.Codes {
			p := f.Codes[j].Profile()
			if p.Runs > 0 {
				rows = append(rows, row{form: i, p: p})
				byForm[i] += p.Nanos
			}
		}
	}
	slices.SortFunc(rows, func(a, b row) int { return int(b.p.Nanos - a.p.Nanos) })
	var b strings.Builder
	var entry int64
	for i, ns := range byForm {
		if forms[i] != st.Form(tr.headAt) {
			entry += ns
		}
	}
	fmt.Fprintf(&b, "%dx%d picture on %s: %.1f ms an encode, the entry's kernels %.1f ms\n", w, h, where,
		float64(per.Microseconds())/1e3, float64(entry)/1e6/n)
	for i, ns := range byForm {
		if ns > 0 {
			fmt.Fprintf(&b, "  form %d of %d: %.1f ms a picture\n", i, len(forms), float64(ns)/1e6/n)
		}
	}
	for _, r := range rows[:min(len(rows), 30)] {
		fmt.Fprintf(&b, "  form %d %-80.80s %8.2f ms %6.1f launches calls %v n %d serial %v work %d\n", r.form, r.p.Name,
			float64(r.p.Nanos)/1e6/n, float64(r.p.Runs)/n, r.p.Calls, r.p.N, r.p.Serial, r.p.Work)
	}
	t.Log(b.String())
}
