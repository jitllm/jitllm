package convert

import (
	"strings"
	"testing"
	"testing/fstest"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestTheProcessorStatesTheNormalisation holds that a publisher's processor
// config is what a picture is normalised by, over the default its class
// states. The weights were trained under the processor the publisher ships,
// so a class default that disagrees with it normalises a picture wrongly and
// nothing downstream can tell.
func TestTheProcessorStatesTheNormalisation(t *testing.T) {
	const classMean, classStd = 0.48145466, 0.26862954
	dflt := func() *jlm.Vision {
		return &jlm.Vision{
			Mean: [3]float32{classMean, 0.4578275, 0.40821073},
			Std:  [3]float32{classStd, 0.26130258, 0.27577711},
		}
	}
	dirOf := func(body string) hfDir {
		f := fstest.MapFS{}
		if body != "" {
			f["preprocessor_config.json"] = &fstest.MapFile{Data: []byte(body)}
		}
		return hfDir{f, "test"}
	}

	t.Run("no processor config keeps the class's own", func(t *testing.T) {
		v := dflt()
		if err := processorNormalisation(dirOf(""), v); err != nil {
			t.Fatal(err)
		}
		if v.Mean[0] != classMean || v.Std[0] != classStd {
			t.Errorf("VIOLATION: with no processor config the channels became %v / %v", v.Mean, v.Std)
		}
	})

	t.Run("the processor's channels are taken", func(t *testing.T) {
		v := dflt()
		if err := processorNormalisation(dirOf(`{"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.25, 0.125]}`), v); err != nil {
			t.Fatal(err)
		}
		if v.Mean != [3]float32{0.5, 0.5, 0.5} {
			t.Errorf("VIOLATION: the processor states a mean of 0.5 a channel and the container holds %v", v.Mean)
		}
		if v.Std != [3]float32{0.5, 0.25, 0.125} {
			t.Errorf("VIOLATION: the processor's standard deviations are not the container's: %v", v.Std)
		}
	})

	t.Run("a channel the processor does not state keeps the class's", func(t *testing.T) {
		v := dflt()
		if err := processorNormalisation(dirOf(`{"image_std": [0.5, 0.5, 0.5]}`), v); err != nil {
			t.Fatal(err)
		}
		if v.Mean[0] != classMean {
			t.Errorf("VIOLATION: a processor stating no mean moved it to %v", v.Mean)
		}
		if v.Std[0] != 0.5 {
			t.Errorf("VIOLATION: the standard deviation it does state was not taken: %v", v.Std)
		}
	})

	for _, c := range []struct{ name, body, says string }{
		{"two channels", `{"image_mean": [0.5, 0.5]}`, "states 2 channels"},
		{"a zero divisor", `{"image_std": [0.5, 0, 0.5]}`, "standard deviation of zero"},
	} {
		t.Run("refuses "+c.name, func(t *testing.T) {
			err := processorNormalisation(dirOf(c.body), dflt())
			if err == nil {
				t.Fatalf("VIOLATION: %s was accepted", c.name)
			}
			if !strings.Contains(err.Error(), c.says) {
				t.Errorf("VIOLATION: %s is refused as %q, which does not say %q", c.name, err, c.says)
			}
		})
	}
}
