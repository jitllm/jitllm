package engine

import (
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestStreamedPagesAreReadOnce: every block streamed through one card, the
// CPU not listed, under a host budget twice the model, with the packed arena
// given what that budget has left after the weights, as cmd/jitllm gives it.
// The host page cache keeps the pages the card streams, so across a prompt of
// several chunks and the tokens after it the container is read once: no
// chunk of a page is read twice (jlm.File.ReadAgainBytes), the bytes the
// pager's syscalls asked for (jlm.File.ReadBytes) are the file's, and the
// decoded tokens read nothing.
//
// It runs a dense model on a card of half its weights, and gpt-oss-20b, the
// mixture the report was taken on, on a card of a sixth: a card reads an
// expert page in several reads, and the cache must end up holding it whole.
//
// VIOLATION SIGNATURE. The same placement under a cache ceiling half the
// model reads more than the file: the counter sees a page read twice. On the
// code before the fix, gpt-oss-20b's arm read 4.6x its file: the cache took
// a card's first read of each expert page and refused the rest, and every
// later read of the page went to the file.
func TestStreamedPagesAreReadOnce(t *testing.T) {
	for _, tc := range []struct {
		name string
		card uint64
	}{
		{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", 2},
		{"gpt-oss-20b-MXFP4.gguf", 6},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(tc.name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) {
					t.Run("fits", func(t *testing.T) { streamedPagesReadOnce(t, path, spec, tc.card, true) })
					t.Run("violation-ceiling-below-the-model", func(t *testing.T) { streamedPagesReadOnce(t, path, spec, tc.card, false) })
				})
			}
		})
	}
}

func streamedPagesReadOnce(t *testing.T, path, spec string, part uint64, fits bool) {
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	size := uint64(fi.Size())
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	weights, nl := m.WeightBytes(), m.Cfg.NLayer
	host, arena := 2*weights, weights
	if !fits {
		host, arena = weights/2, 0
	}
	card := weights / part
	ds := spec + "=" + strconv.FormatUint(card, 10)
	g, err := openGPU(t, gpu.WithDevices(ds), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithArena(arena))
	if err != nil || g == nil {
		noDevice(t, ds, err)
	}
	defer g.Close()

	pc := NewPageCache(sched.Auto())
	pc.ceiling = func(uint64) uint64 { return host }
	defer pc.Close()
	const chunk = 16
	st := testInstance(t, m, 256, WithKVF16(false), WithDevices(spec), WithPageCache(pc),
		WithPrefillChunk(chunk), WithPlacement(Placement{Rest: &Place{On: spec, Stream: true}}))
	defer st.Close()
	if err := st.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if st.devCount() != nl {
		t.Fatalf("streamed %d of %d blocks on %s: %s", st.devCount(), nl, spec, g.Err())
	}
	ids := m.Vocab.Encode(strings.Repeat("The capital of France is a city that many people visit every year. ", 6), true)
	if len(ids) < 4*chunk {
		t.Fatalf("a prompt of %d tokens is under four %d-row chunks", len(ids), chunk)
	}
	logits, err := st.Prefill(ids)
	if err != nil {
		t.Fatal(err)
	}
	prompt := uint64(m.Container.ReadBytes())
	const ntok = 4
	for range ntok {
		if logits, err = st.Forward(Greedy(logits)); err != nil {
			t.Fatal(err)
		}
	}
	read := uint64(m.Container.ReadBytes())
	again := m.Container.ReadAgainBytes()
	ps := g.Stats()
	t.Logf("%s under a %d-byte host ceiling, a %d-byte arena: %d-byte file, %d read by the prompt (%d tokens, %d-row chunks), %d by %d tokens, %d of it chunks of pages read before; %d page-ins; reserved %d; cache %s",
		spec, host, arena, size, prompt, len(ids), chunk, read-prompt, ntok, again, ps.PageIns, g.HostReserved(), pc.Stats())
	if ps.PageIns <= nl {
		t.Fatalf("%d page-in(s) over %d blocks: the blocks did not stream", ps.PageIns, nl)
	}
	if !fits {
		if read <= size || again == 0 {
			t.Fatalf("under a ceiling half the model the pager read %d bytes of a %d-byte file, %d of them again: "+
				"the counters never saw a page read twice", read, size, again)
		}
		return
	}
	if again != 0 {
		t.Errorf("%d bytes of chunks the pager had read before were read again under a host budget twice the model", again)
	}
	// A read asks for whole chunks, so a page's last chunk is rounded up:
	// the bytes asked can pass the file by under a chunk a page.
	if limit := size + uint64(m.Container.NPages())*m.Container.ChunkBytes(); read > limit {
		t.Errorf("the pager read %d bytes of a %d-byte file (%.2fx) under a host budget twice the model, past its %d pages' rounding: "+
			"a streamed page the cache had room for was read again", read, size, float64(read)/float64(size), m.Container.NPages())
	}
	if read != prompt {
		t.Errorf("%d tokens after the prompt read %d bytes: every page was read by then", ntok, read-prompt)
	}
}
