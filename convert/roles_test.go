package convert

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestEveryTensorHasARole walks every model in the model directory and requires that each
// tensor maps onto a role and a type the container defines.
//
// It is the writing-side gate on "a container needs no knowledge of the
// source format": a name the converter cannot place would otherwise be
// dropped, and a dropped tensor is a model that loads and is wrong. So
// identify() refuses, and this says which names would make it refuse.
//
// A model whose architecture is unsupported is expected to have tensors with no
// role (state-space blocks, for instance): those are reported, not failed,
// because the converter refuses them earlier and for a better reason.
func TestEveryTensorHasARole(t *testing.T) {
	paths := testmodels.Glob("*.gguf")
	if len(paths) == 0 {
		testmodels.Missing(t, "%s", "MODEL MISSING: no *.gguf in "+testmodels.Dir()+" (set JITLLM_MODELS to the model directory) -- this gate proved nothing")
	}
	vocab := testNames(t)
	seenRole := map[jlm.Role]int{}
	unplaced := map[string]string{} // name -> first model that has it
	unlisted := map[quant.Type]string{}
	files, tensors := 0, 0
	// One file can be singled out, and there is deliberately no size cap:
	// gguf.Open reads only the header, so size is never what makes this slow
	// (a slow run means a busy box), and a cap would skip the large models.
	pick := os.Getenv("JITLLM_ROLE_MODEL")
	for _, p := range paths {
		if pick != "" && !strings.Contains(p, pick) {
			continue
		}
		f, err := gguf.Open(p)
		if err != nil {
			continue
		}
		files++
		_, cfgErr := configOf(f)
		// configOf cannot read a bare mmproj (no text config), and the clip
		// override must not swallow a real refusal: an unimplemented projector
		// is a scope decision (ErrNotImplemented), not a missing role.
		supported := cfgErr == nil
		var vis *vision
		var proj *projStates
		if f.Arch() == "clip" {
			// A bare mmproj has no text config: visionOf is where the projector
			// list lives and where an unimplemented one is refused.
			var visErr error
			vis, proj, visErr = visionOf(f, nil)
			supported = !errors.Is(visErr, ErrNotImplemented)
		}
		var names *towerVocab
		if vis != nil {
			if names, err = towerVocabOf(vis, vocab); err != nil {
				t.Fatalf("%s: %v", filepath.Base(p), err)
			}
		}
		renames := towerNames(f, proj)
		gathered := func(string) bool { return false }
		if proj != nil {
			st, err := proj.statement()
			if err != nil {
				t.Fatalf("%s: %v", filepath.Base(p), err)
			}
			gathered = st.gatherReads
		}
		for i := range f.Tensors {
			n := f.Tensors[i].Name
			if r, ok := renames[n]; ok {
				n = r
			}
			tensors++
			// A tower's tensors are named as conversion names them
			// (towerRoleOf), and the ones it reads into another or not at all
			// are accounted for by the same predicates sourceOf uses.
			var role jlm.Role
			var err error
			switch {
			case vis != nil && (names.unreadName(n) || gathered(n)):
				continue
			case vis != nil:
				role, _, _, err = names.roleOf(n)
			default:
				role, _, _, err = vocab.identify(n)
			}
			if err != nil {
				// A tensor-level ErrNotImplemented is a scope decision too, even
				// for an architecture configOf accepts.
				if errors.Is(err, ErrNotImplemented) {
					unplaced[n] = filepath.Base(p)
				} else if supported {
					t.Errorf("%s: %v", filepath.Base(p), err)
				} else {
					unplaced[n] = filepath.Base(p)
				}
				continue
			}
			// A state-space in_proj is split at conversion (unfuseSSD, unfuseShortConv,
			// unfuseScan): its role names the source and stays reserved, since
			// no container carries one. A staging role is written as the block
			// role it is (blockRole).
			if !blockRole(role).Valid() && role != jlm.RoleFusedInProj {
				t.Errorf("%s: %q mapped to %v, which the schema does not name", filepath.Base(p), n, role)
			}
			seenRole[role]++
			// The type check is scoped the same way: an unsupported
			// architecture may also carry a weight type this engine has no
			// kernel for, and the refusal for that belongs to configOf.
			// An I32 tensor (DeepSeek V4's token table) is its values as F32
			// (i32AsF32), and a ternary type with no code is re-packed
			// (ternaryGGUF), so the types they become are checked.
			stored := []quant.Type{f.Tensors[i].Type}
			if repackedTernary(stored[0]) {
				stored = ternaryPacked()
			}
			if stored[0] == quant.Type(26) {
				stored = []quant.Type{quant.F32}
			}
			for _, st := range stored {
				if _, err := typeOf(st); errors.Is(err, ErrNotImplemented) {
					unlisted[st] = filepath.Base(p)
				} else if err != nil && supported {
					t.Errorf("%s: %q: %v", filepath.Base(p), n, err)
				}
			}
		}
		f.Close()
	}
	if files == 0 || tensors == 0 {
		t.Fatal("no tensors examined -- this gate proved nothing")
	}
	t.Logf("%d files, %d tensors, %d distinct roles used", files, tensors, len(seenRole))
	for n, m := range unplaced {
		t.Logf("no role for %-34s (%s, architecture not implemented)", n, m)
	}
	for ty, m := range unlisted {
		t.Logf("weight type %s not implemented (%s)", ty, m)
	}

	// And the inverse mapping is checked: a type code that does not
	// round-trip is a container the engine cannot run.
	for ty := jlm.TypeF32; ty <= jlm.TypeQ6S; ty++ {
		st, ok := sourceType(ty)
		if !ok {
			t.Errorf("%v has no source type", ty)
			continue
		}
		back, err := typeOf(st)
		if err != nil || back != ty {
			t.Errorf("%v -> %v -> %v, %v", ty, st, back, err)
		}
	}
}

// TestGLM4VMergerHasNoBiases: GLM-4.xV's merger, transformers'
// Glm4vVisionPatchMerger as Glm4vVisionModel builds it (bias=False), has no
// bias on its gate, up and down projections, and no published tower carries
// one; a tower file that does is not GLM-4.xV's, so those names take no role
// and its conversion is refused. The weights beside them take theirs.
func TestGLM4VMergerHasNoBiases(t *testing.T) {
	vocab, err := readTensorNames()
	if err != nil {
		t.Fatal(err)
	}
	names, err := towerVocabOf(&vision{Projector: Projector{Name: "glm4v"}, NLayer: 2}, vocab)
	if err != nil {
		t.Fatal(err)
	}
	for _, part := range []string{"gate", "up", "down"} {
		if _, _, _, err := names.roleOf("mm." + part + ".weight"); err != nil {
			t.Errorf("mm.%s.weight: %v", part, err)
		}
		if r, _, _, err := names.roleOf("mm." + part + ".bias"); err == nil {
			t.Errorf("VIOLATION: a GLM-4.xV tower's mm.%s.bias takes role %v", part, r)
		}
	}
}
