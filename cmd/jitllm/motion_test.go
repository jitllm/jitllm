package main

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/format/npz"
	"github.com/jitllm/jitllm/model"
)

const motionModel = "kimodo/kimodo-soma-test.jlm"

// readMotion is the arrays of the motion file at path.
func readMotion(t *testing.T, path string) []npz.Array {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		t.Fatal(err)
	}
	a, err := npz.Read(f, fi.Size())
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// motionBand is how far a sample whose rows follow another's in a
// denoising pass may sit from the motion made alone: the attention's key
// tiles fall otherwise over its rows (engine's kimodoMotionBound).
const motionBand = 1e-6

// sameArrays fails unless got is want by name and shape, and every value
// equal -- or, with band above 0, each array within band NMSE of want's;
// it is the worst NMSE.
func sameArrays(t *testing.T, what string, got, want []npz.Array, band float64) float64 {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d arrays, want %d", what, len(got), len(want))
	}
	worst := 0.0
	for i := range want {
		if got[i].Name != want[i].Name || !slices.Equal(got[i].Shape, want[i].Shape) {
			t.Fatalf("%s: array %d is %s %v, want %s %v", what, i, got[i].Name, got[i].Shape, want[i].Name, want[i].Shape)
		}
		var num, den float64
		for k, w := range want[i].Data {
			d := float64(got[i].Data[k]) - float64(w)
			num += d * d
			den += float64(w) * float64(w)
		}
		e := num / max(den, 1e-30)
		worst = max(worst, e)
		if band == 0 && !slices.Equal(got[i].Data, want[i].Data) || e > band && band > 0 {
			t.Fatalf("%s: %s at NMSE %.3e of the engine's (band %.0e)", what, got[i].Name, e, band)
		}
	}
	return worst
}

// TestMotionWritesTheMotionFile is `jitllm motion` against the engine: one
// sample is <output>.npz, several are <output>/<name>_NN.npz, each the
// publisher's seven arrays by name and shape (frames first), and each the
// motion the instance makes for that request and seed: bit for bit where
// its rows are a pass's first, within motionBand where they follow. The
// violation: two seeds make two motions, and a sample is not the other
// seed's.
func TestMotionWritesTheMotionFile(t *testing.T) {
	path := modelPath(t, motionModel)
	dir := t.TempDir()
	text := "a person walks forward and waves"
	args := func(out string, samples int) []string {
		return []string{"-output", out, "-samples", fmt.Sprint(samples), "-frames", "40", "-steps", "4", "-seed", "5", "-devices", "cpu", path, text}
	}
	one := filepath.Join(dir, "one")
	if _, stderr, err := capture(t, func() error { return motionCmd(args(one, 1)) }); err != nil {
		t.Fatalf("%v\n%s", err, stderr)
	}
	two := filepath.Join(dir, "walk")
	if _, stderr, err := capture(t, func() error { return motionCmd(args(two, 2)) }); err != nil {
		t.Fatalf("%v\n%s", err, stderr)
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	in, err := engine.NewInstance(m, motionPositions)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	want := make([][]npz.Array, 2)
	for i := range want {
		r, err := in.GenerateMotion(engine.MotionRequest{Text: text, Frames: 40, Steps: 4, Seed: 5 + uint32(i)})
		if err != nil {
			t.Fatal(err)
		}
		want[i] = r.Arrays()
	}
	names := map[string][]int{"posed_joints": {40, 30, 3}, "global_rot_mats": {40, 30, 3, 3}, "local_rot_mats": {40, 30, 3, 3},
		"foot_contacts": {40, 4}, "smooth_root_pos": {40, 3}, "root_positions": {40, 3}, "global_root_heading": {40, 2}}
	got := readMotion(t, one+".npz")
	for _, a := range got {
		if s, ok := names[a.Name]; !ok || !slices.Equal(s, a.Shape) {
			t.Fatalf("the motion file's %s is of shape %v, and the publisher's of %v", a.Name, a.Shape, s)
		}
	}
	if len(got) != len(names) {
		t.Fatalf("the motion file holds %d arrays, and the publisher's %d", len(got), len(names))
	}
	sameArrays(t, "one sample", got, want[0], 0)
	sameArrays(t, "sample 0 of two", readMotion(t, filepath.Join(two, "walk_00.npz")), want[0], 0)
	far := sameArrays(t, "sample 1 of two", readMotion(t, filepath.Join(two, "walk_01.npz")), want[1], motionBand)
	if slices.Equal(want[0][0].Data, want[1][0].Data) {
		t.Fatal("VIOLATION: seeds 5 and 6 made the same motion")
	}
	t.Logf("one.npz and walk/walk_00,01.npz: the publisher's seven arrays, the first sample the engine's motion bit for bit, the second at NMSE %.3e", far)
}
