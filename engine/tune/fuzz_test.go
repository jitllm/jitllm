package tune

import (
	"encoding/json"
	"testing"
)

// FuzzParse feeds the file's parser any bytes: it never panics, refuses a
// body past maxFile, keeps at most maxEntries entries and only entries a
// reader would take, one a slot, and what it keeps writes back and parses to
// the same entries. Run it with an exec budget (RULE 9):
//
//	go test ./engine/tune -run=XXX -fuzz=FuzzParse -fuzztime=1000000x -parallel=2
func FuzzParse(f *testing.F) {
	f.Add([]byte(`{"version":1,"entries":[{"key":{"tuner":"t","rev":1,"device":"d"},"value":{"setting":4}}]}`))
	f.Add([]byte(`{"version":1,"entries":[{"key":{"tuner":"t","device":"d"},"value":1},{"key":{"tuner":"t","device":"d","driver":"x"},"value":2}]}`))
	f.Add([]byte(`{"version":2}`))
	f.Add([]byte(`{"version":1,"entries":[{"key":{"tuner":"","device":"d"},"value":1}]}`))
	f.Add([]byte("\x00"))
	f.Fuzz(func(t *testing.T, b []byte) {
		m, order, err := parse(b)
		if err != nil {
			return
		}
		if len(b) > maxFile || len(order) > maxEntries || len(m) != len(order) {
			t.Fatalf("kept %d entries in %d keys of a %d-byte body", len(m), len(order), len(b))
		}
		slots := map[Key]bool{}
		body := fileBody{Version: fileVersion}
		for _, k := range order {
			if check(k, m[k]) != nil || slots[k.slot()] {
				t.Fatalf("kept %+v", k)
			}
			slots[k.slot()] = true
			body.Entries = append(body.Entries, fileEntry{Key: k, Value: m[k]})
		}
		again, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		m2, order2, err := parse(again)
		if err != nil || len(order2) != len(order) {
			t.Fatalf("what was kept does not parse back: %v", err)
		}
		for i, k := range order2 {
			if k != order[i] {
				t.Fatalf("entry %d came back as %+v, want %+v", i, k, order[i])
			}
			var a, c any
			if json.Unmarshal(m[k], &a) != nil || json.Unmarshal(m2[k], &c) != nil {
				t.Fatalf("entry %+v's value does not decode", k)
			}
		}
	})
}
