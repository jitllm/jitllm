package convert

import "testing"

// TestHFKeysAreTheSourcesOwn holds that a safetensors source's keys reach a
// recipe at the dotted paths its own publisher wrote. A statement that must
// address another file format's key names cannot be written against the file
// in front of it, which is why a tower stated only in GGUF's vocabulary could
// not be stated from safetensors at all.
func TestHFKeysAreTheSourcesOwn(t *testing.T) {
	// The shape SmolVLM-256M-Instruct's config.json states, its vision side
	// and the roots a projector reads, with an array of each kind beside it.
	raw := []byte(`{
	  "model_type": "idefics3",
	  "scale_factor": 4,
	  "image_token_id": 49190,
	  "tie_word_embeddings": false,
	  "architectures": ["Idefics3ForConditionalGeneration"],
	  "text_config": {"hidden_size": 576},
	  "vision_config": {
	    "num_hidden_layers": 12, "hidden_size": 768, "num_attention_heads": 12,
	    "intermediate_size": 3072, "image_size": 512, "patch_size": 16,
	    "layer_norm_eps": 1e-06, "hidden_act": "gelu_pytorch_tanh",
	    "image_mean": [0.5, 0.5, 0.5]
	  }
	}`)
	src, err := hfKeys(raw)
	if err != nil {
		t.Fatal(err)
	}
	d := src.AsDict()

	for _, c := range []struct {
		path string
		want int64
	}{
		{"vision_config.num_hidden_layers", 12},
		{"vision_config.hidden_size", 768},
		{"vision_config.num_attention_heads", 12},
		{"vision_config.intermediate_size", 3072},
		{"vision_config.image_size", 512},
		{"vision_config.patch_size", 16},
		{"text_config.hidden_size", 576},
		{"scale_factor", 4},
		{"image_token_id", 49190},
	} {
		v, ok := d.Get(c.path)
		if !ok {
			t.Errorf("VIOLATION: %s is not a key of the source", c.path)
			continue
		}
		if !v.IsInt() || v.AsInt() != c.want {
			t.Errorf("VIOLATION: %s is %v, wants %d", c.path, v, c.want)
		}
	}

	// A whole number arrives as one, so a width divides; a real one does not.
	if v, ok := d.Get("vision_config.layer_norm_eps"); !ok || !v.IsFloat() {
		t.Errorf("VIOLATION: layer_norm_eps is %v, wants a real number", v)
	}
	if v, ok := d.Get("vision_config.hidden_act"); !ok || !v.IsString() || v.AsString() != "gelu_pytorch_tanh" {
		t.Errorf("VIOLATION: hidden_act is %v", v)
	}
	if v, ok := d.Get("tie_word_embeddings"); !ok || !v.IsBool() || v.AsBool() {
		t.Errorf("VIOLATION: tie_word_embeddings is %v, wants false", v)
	}
	if v, ok := d.Get("vision_config.image_mean"); !ok || !v.IsList() || v.AsList().Len() != 3 {
		t.Errorf("VIOLATION: image_mean is %v, wants three numbers", v)
	}
	// A list of anything but numbers is no hyperparameter, so it is not a key.
	if v, ok := d.Get("architectures"); ok {
		t.Errorf("VIOLATION: architectures reached the recipe as %v", v)
	}
	// An object is a path, never a value of its own.
	if v, ok := d.Get("vision_config"); ok {
		t.Errorf("VIOLATION: vision_config itself reached the recipe as %v", v)
	}
}
