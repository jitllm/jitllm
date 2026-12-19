package engine

import (
	"testing"

	"github.com/jitllm/jitllm/model"
)

// TestAnEntrysBlocksHeatAlone encodes a clip on a model whose container states
// both a picture entry and a clip entry, whose blocks share the second page
// array, and holds that the clip's blocks gained heat and the picture's gained
// none. The heat decides which pages a budget keeps, so one counter for the
// whole array would heat an entry nothing ran and leave the one that ran cold.
func TestAnEntrysBlocksHeatAlone(t *testing.T) {
	m := d1OmniOpen(t)
	defer m.Close()
	clip, _ := voiceClip(t)
	s := testInstance(t, m, 256)
	defer s.Close()

	blocksOf := func(k model.InputKind) []int {
		i := m.SegmentOf(k)
		if i < 0 {
			t.Fatalf("the fixture states no entry reading %v, so this gate covers nothing", k)
		}
		sg := m.Segments[i]
		if sg.Dims.NLayer == 0 {
			t.Fatalf("the entry reading %v states no blocks", k)
		}
		li := make([]int, sg.Dims.NLayer)
		for j := range li {
			li[j] = sg.Base + j
		}
		return li
	}
	heat := func(li []int) uint64 {
		var h uint64
		for _, l := range li {
			h += s.fr.Heat(m.Container.PageOf(l))
		}
		return h
	}
	pcm, pixels := blocksOf(model.InputPCM), blocksOf(model.InputPixels)
	for _, l := range pcm {
		for _, p := range pixels {
			if l == p {
				t.Fatalf("block %d is both entries', so this gate cannot tell them apart", l)
			}
		}
	}

	e := &inputEncoder{s: s}
	// Each arm runs one entry and reads both entries' blocks: the one it ran
	// gained heat, the one it did not gained none.
	for _, arm := range []struct {
		name   string
		ran    []int
		idle   []int
		runs   func() error
		idleOf string
	}{
		{"a clip", pcm, pixels, func() error {
			sp, err := m.ClipSpan(clip)
			if err != nil {
				return err
			}
			_, _, err = e.encode(*sp.Input)
			return err
		}, "picture"},
		{"a picture", pixels, pcm, func() error {
			_, _, err := e.picture(principlePicture())
			return err
		}, "clip"},
	} {
		t.Run(arm.name, func(t *testing.T) {
			beforeRan, beforeIdle := heat(arm.ran), heat(arm.idle)
			if err := arm.runs(); err != nil {
				t.Fatal(err)
			}
			gotRan, gotIdle := heat(arm.ran)-beforeRan, heat(arm.idle)-beforeIdle
			if gotRan == 0 {
				t.Errorf("VIOLATION: %s ran %d blocks and their pages gained no heat", arm.name, len(arm.ran))
			}
			if gotIdle != 0 {
				t.Errorf("VIOLATION: %s heated the %s entry's %d blocks by %d, which it never ran", arm.name, arm.idleOf, len(arm.idle), gotIdle)
			}
			t.Logf("%s heated its %d blocks by %d and the %s entry's %d by %d", arm.name, len(arm.ran), gotRan, arm.idleOf, len(arm.idle), gotIdle)
		})
	}
}
