package tok_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/tok"
)

// TestEncodeOffsetsMatchTheTokenizer holds EncodeOffsets to the offsets the
// tokenizers library returns for each checkpoint's own tokenizer.json
// (scripts/offsetsgold.py): ids exactly, and every token's byte range, on
// accents composed and decomposed, CJK, emoji, emails, phone numbers, URLs,
// runs of spaces, control characters and a word past WordPiece's limit. A
// template special must have an empty range; the library puts (0, 0).
func TestEncodeOffsetsMatchTheTokenizer(t *testing.T) {
	goldens := testmodels.RefGlob(t, "tok/testdata/offsets/*.json")
	if len(goldens) == 0 {
		t.Fatal("no golden under testdata/offsets: this gate proved nothing")
	}
	for _, path := range goldens {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var g struct {
			Dir   string `json:"dir"`
			Texts []struct {
				Text    string     `json:"text"`
				IDs     []int32    `json:"ids"`
				Special []int      `json:"special"`
				Offsets [][2]int32 `json:"offsets"`
			} `json:"texts"`
		}
		if err := json.Unmarshal(b, &g); err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		t.Run(strings.TrimSuffix(filepath.Base(path), ".json"), func(t *testing.T) {
			dir := testmodels.Path(filepath.Join("tokclass", g.Dir))
			if _, err := os.Stat(filepath.Join(dir, "tokenizer.json")); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %s/tokenizer.json (set JITLLM_MODELS): this gate proved nothing", dir)
			}
			vc, err := convert.TokenizerOf(dir)
			if err != nil {
				t.Fatal(err)
			}
			v, err := tok.New(vc)
			if err != nil {
				t.Fatal(err)
			}
			var ids []int32
			var offs []tok.Offset
			tokens := 0
			for _, c := range g.Texts {
				ids, offs, err = v.EncodeOffsets(c.Text, true, ids, offs)
				if err != nil {
					t.Fatalf("%q: %v", c.Text, err)
				}
				if !slices.Equal(ids, c.IDs) {
					t.Errorf("%q: ids\n  got  %v\n  want %v", c.Text, ids, c.IDs)
					continue
				}
				enc := v.Encode(c.Text, true)
				if !slices.Equal(enc, ids) && !slices.Equal(enc, ids[:len(ids)-1]) {
					t.Errorf("%q: Encode gives %v, EncodeOffsets %v", c.Text, enc, ids)
				}
				for i, o := range offs {
					if c.Special[i] == 1 && (i == 0 || i == len(offs)-1) {
						if o.Start != o.End {
							t.Errorf("%q: template special %d (id %d) has range %v, want an empty one", c.Text, i, ids[i], o)
						}
						continue
					}
					if want := c.Offsets[i]; o.Start != want[0] || o.End != want[1] {
						t.Errorf("%q: token %d (id %d) at [%d, %d) %q, want [%d, %d) %q", c.Text, i, ids[i],
							o.Start, o.End, c.Text[o.Start:o.End], want[0], want[1], c.Text[want[0]:want[1]])
					}
					tokens++
				}
			}
			t.Logf("%d texts, %d token ranges compared", len(g.Texts), tokens)
			if tokens == 0 {
				t.Fatal("no token range compared: this gate proved nothing")
			}
		})
	}
}
