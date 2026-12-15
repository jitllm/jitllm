package tok

import (
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// TestSpecialsMatchTheLongestFirstScan holds the trie to the scan it
// replaced: the tokens sorted longest first, stably in id order, and the
// first that the text starts with taken. The tokens share prefixes ("<",
// "<|", "<|res...") and repeat texts under other ids and kinds, and each text
// is matched with control tokens counted and not.
//
// VIOLATION SIGNATURE. A trie keeping the last id of a text, or the first
// match rather than the longest, names another token than the scan at some
// position here.
func TestSpecialsMatchTheLongestFirstScan(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 11))
	alpha := []string{"<", "|", "res", "_", "1", "2", ">", "a"}
	var texts []string
	var user []bool
	for range 400 {
		var b strings.Builder
		for range 1 + r.IntN(6) {
			b.WriteString(alpha[r.IntN(len(alpha))])
		}
		texts = append(texts, b.String())
		user = append(user, r.IntN(3) == 0)
	}
	texts = append(texts, texts[3], texts[10])
	user = append(user, !user[3], !user[10])

	s := newSpecials()
	for id, x := range texts {
		s.add(x, int32(id), user[id])
	}
	order := make([]int32, len(texts))
	for i := range order {
		order[i] = int32(i)
	}
	slices.SortStableFunc(order, func(a, b int32) int { return len(texts[b]) - len(texts[a]) })
	scan := func(text string, control bool) (int32, int) {
		for _, id := range order {
			if !control && !user[id] {
				continue
			}
			if strings.HasPrefix(text, texts[id]) {
				return id, len(texts[id])
			}
		}
		return -1, 0
	}

	matched := 0
	for range 300 {
		var b strings.Builder
		for range 1 + r.IntN(30) {
			b.WriteString(alpha[r.IntN(len(alpha))])
		}
		text := b.String()
		for i := range len(text) {
			for _, control := range []bool{true, false} {
				wid, wn := scan(text[i:], control)
				gid, gn := s.match(text[i:], control)
				if gid != wid || gn != wn {
					t.Fatalf("%q at %d (control %v): the trie took %d of %d bytes, the scan %d of %d",
						text, i, control, gid, gn, wid, wn)
				}
				if wid >= 0 {
					matched++
				}
			}
		}
	}
	if matched < 1000 {
		t.Fatalf("only %d positions matched a token: the gate compares misses", matched)
	}
	t.Logf("%d positions matched a token, every one as the scan did", matched)
}
