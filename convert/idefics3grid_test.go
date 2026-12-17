package convert

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/tok"
)

const (
	graniteDoclingText = "granite-docling-258M-Q8_0.gguf"
	graniteDoclingProj = "mmproj-granite-docling-258M-Q8_0.gguf"
	smolVLM256MText    = "SmolVLM-256M-Instruct-Q8_0.gguf"
	smolVLM256MProj    = "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"
)

// idefics3Source is the source the GGUF pair's names (under the model
// directory) convert to, the mmproj's clip.vision.preproc_image_size set to
// edge where edge is not 0 and the publisher's size.longest_edge longest
// where longest is not 0; the first long_tiles step its stater wrote, and
// the rows of its markers' table.
func idefics3Source(t *testing.T, text, proj string, edge uint64, longest int) (*jlm.Source, jlm.PreStep, int, error) {
	t.Helper()
	src, mm := testmodels.Path(text), testmodels.Path(proj)
	for _, f := range []string{src, mm} {
		if !fileExists(f) {
			testmodels.Missing(t, "MODEL MISSING: %s (internal/testmodels/fetch.sh) -- this gate proved nothing", f)
		}
	}
	var o options
	var cut jlm.PreStep
	o.pictureStep = func(s *jlm.PreStep) {
		if s.Kind == kindOf(t, "long_tiles") && cut.Ints == nil {
			cut = *s
			cut.Ints = slices.Clone(s.Ints)
		}
	}
	if longest != 0 {
		o.modelConfig = t.TempDir()
		body := `{"size": {"longest_edge": ` + strconv.Itoa(longest) + `}, "max_image_size": {"longest_edge": 512}}`
		for name, b := range map[string]string{"config.json": "{}", "preprocessor_config.json": body} {
			if err := os.WriteFile(filepath.Join(o.modelConfig, name), []byte(b), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	f, err := gguf.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	vf, err := gguf.Open(mm)
	if err != nil {
		t.Fatal(err)
	}
	defer vf.Close()
	if edge != 0 {
		vf.KV["clip.vision.preproc_image_size"] = meta.MakeUint(edge)
	}
	s, err := buildGGUF(f, vf, src, mm, o)
	if err != nil {
		return nil, cut, 0, err
	}
	rows := 0
	for i := range s.Tensors {
		if e := &s.Tensors[i]; e.Role == jlm.RoleVTileMarks {
			rows = int(e.Dims[1])
		}
	}
	return s, cut, rows, nil
}

// TestIdefics3GridFollowsTheStatedSizes holds idefics3's cut and its
// <row_R_col_C> markers' table to the sizes the model states: the mmproj's
// clip.vision.preproc_image_size (Granite-Docling's 2048), else the
// publisher's size.longest_edge (WithModelConfig), which outranks it, else
// the class's four tiles a side (SmolVLM-256M's mmproj states none); the
// grid's side is that edge in whole tiles. The violations: a stated edge of
// five or six tiles a side (six the side the statement once wrote as a
// literal) is refused naming the marker Granite-Docling's vocabulary lacks,
// an edge no int32 holds is refused, and an mmproj stating three tiles a
// side cuts three, not the class's four.
func TestIdefics3GridFollowsTheStatedSizes(t *testing.T) {
	for _, c := range []struct {
		name       string
		text, proj string
		edge       uint64
		longest    int
		wantEdge   int32
		wantGrid   int32
		refused    string
	}{
		{name: "granite, the mmproj's edge", text: graniteDoclingText, proj: graniteDoclingProj, wantEdge: 2048, wantGrid: 4},
		{name: "granite, an mmproj of three tiles", text: graniteDoclingText, proj: graniteDoclingProj, edge: 1536,
			wantEdge: 1536, wantGrid: 3},
		{name: "granite, the config over the mmproj", text: graniteDoclingText, proj: graniteDoclingProj, longest: 1024,
			wantEdge: 1024, wantGrid: 2},
		{name: "smolvlm, the class's four tiles", text: smolVLM256MText, proj: smolVLM256MProj, wantEdge: 2048, wantGrid: 4},
		{name: "smolvlm, the config's edge", text: smolVLM256MText, proj: smolVLM256MProj, longest: 3072,
			wantEdge: 3072, wantGrid: 6},
		{name: "granite, five tiles", text: graniteDoclingText, proj: graniteDoclingProj, longest: 2560,
			refused: "<row_1_col_5>"},
		{name: "granite, the literal six", text: graniteDoclingText, proj: graniteDoclingProj, longest: 3072,
			refused: "<row_1_col_5>"},
		{name: "granite, an edge past an int32", text: graniteDoclingText, proj: graniteDoclingProj, edge: 1 << 32,
			refused: "resizes a picture's longer side to 4294967296 pixels"},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, cut, rows, err := idefics3Source(t, c.text, c.proj, c.edge, c.longest)
			if c.refused != "" {
				if err == nil || !strings.Contains(err.Error(), c.refused) {
					t.Fatalf("converted (%v), want a refusal naming %s", err, c.refused)
				}
				t.Logf("refused: %v", err)
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(cut.Ints) < 3 || cut.Ints[0] != c.wantEdge || cut.Ints[2] != c.wantGrid {
				t.Fatalf("the cut is %v, want the longer side to %d and a grid of %d", cut.Ints, c.wantEdge, c.wantGrid)
			}
			// "\n", "\n\n" in its tokens, the fake token and <global-img>,
			// then a fake token and a marker per cell.
			if want := 3 + int(cut.Ints[1]) + 2*int(c.wantGrid*c.wantGrid); rows != want {
				t.Fatalf("the markers' table holds %d rows, want %d for a grid of %d", rows, want, c.wantGrid)
			}
			t.Logf("the cut %v, %d marker rows", cut.Ints, rows)
		})
	}
}

// TestIdefics3MarkersFollowTheProcessor holds the prompt Granite-Docling's
// container lays out for a picture to the token ids transformers'
// Idefics3Processor expands "<image>" to under its publisher's processor
// (scripts/idefics3markers.py): a real document and photo and a sweep of
// sizes, each square's marker rows (its geometry's runs into the markers'
// table, read as the tokens the statement names) around its image rows.
// The violation: the publisher's edge cut to 1536 pixels lays out some
// picture otherwise.
func TestIdefics3MarkersFollowTheProcessor(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "golden", "idefics3", "markers.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Transformers string `json:"transformers"`
		Pictures     []struct {
			Name string `json:"name"`
			W    int    `json:"w"`
			H    int    `json:"h"`
			IDs  []int  `json:"ids"`
		} `json:"pictures"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	if len(g.Pictures) == 0 {
		t.Fatal("no pictures")
	}
	layouts := func(longest int) [][]int {
		s, cut, _, err := idefics3Source(t, graniteDoclingText, graniteDoclingProj, 0, longest)
		if err != nil {
			t.Fatal(err)
		}
		voc, err := tok.New(s.Vocab)
		if err != nil {
			t.Fatal(err)
		}
		id := func(p string) int {
			x, ok := voc.ID(p)
			if !ok {
				t.Fatalf("%q is no token of Granite-Docling's vocabulary", p)
			}
			return int(x)
		}
		if cut.Ints[1] != 1 {
			t.Fatalf("\"\\n\\n\" is %d tokens of this vocabulary, the gate reads one", cut.Ints[1])
		}
		ids := []int{id("\n"), id("\n\n"), id("<fake_token_around_image>"), id("<global-img>")}
		for r := range int(cut.Ints[2]) {
			for c := range int(cut.Ints[2]) {
				ids = append(ids, id("<fake_token_around_image>"), id(fmt.Sprintf("<row_%d_col_%d>", r+1, c+1)))
			}
		}
		v := s.Vision
		side := int(v.ImageSize / v.PatchSize / v.Scale)
		var out [][]int
		for _, p := range g.Pictures {
			var got []int
			run := func(at, n int) {
				for k := range n {
					got = append(got, ids[at-1+k])
				}
			}
			_, n, err := model.GeometrySquare(v.Segment.Geometry, p.W, p.H, 0)
			if err != nil {
				t.Fatalf("%s: %v", p.Name, err)
			}
			for i := range n {
				sq, _, err := model.GeometrySquare(v.Segment.Geometry, p.W, p.H, i)
				if err != nil {
					t.Fatalf("%s: %v", p.Name, err)
				}
				run(sq.Mark, sq.MarkN)
				got = append(got, -side*side)
				run(sq.Trail, sq.TrailN)
			}
			out = append(out, got)
		}
		return out
	}
	got := layouts(0)
	for i, p := range g.Pictures {
		if !slices.Equal(got[i], p.IDs) {
			t.Errorf("%s (%dx%d) lays out %v, the processor's %v", p.Name, p.W, p.H, got[i], p.IDs)
		}
	}
	seen, cut := 0, layouts(1536)
	for i, p := range g.Pictures {
		if !slices.Equal(cut[i], p.IDs) {
			seen++
		}
	}
	if seen == 0 {
		t.Error("a longest edge of 1536 lays out every picture as the processor does: the gate cannot see the grid")
	}
	t.Logf("%d pictures laid out as transformers %s's processor lays them out; an edge of 1536 lays out %d otherwise",
		len(g.Pictures), g.Transformers, seen)
}
