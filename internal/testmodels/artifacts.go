package testmodels

// fetchable is one public artifact: its path inside FetchedDir, the URL its
// publisher serves it at (pinned to a commit, so the bytes cannot move under
// the hash) and its sha256.
type fetchable struct {
	name, url, sha256 string
}

// lcppTemplates is the GGUF oracle's models/templates directory at one
// commit: engine's tool-syntax gates read the families tok/jinja's set does
// not carry from it.
const lcppTemplates = "https://raw.githubusercontent.com/ggml-org/llama.cpp/96585a55b40f7262bffabb0093e13ed3de24f4e7/models/templates/"

// artifacts is the table Fetched reads. A test that reads a new public file
// adds its line here, its sha256 taken from the file the URL serves.
func artifacts() []fetchable {
	return []fetchable{
		{"templates/Apertus-8B-Instruct.jinja", lcppTemplates + "Apertus-8B-Instruct.jinja", "dea688e9f24a339a0d2504f6840852adbcedb082373172a0b82ca2c55996768d"},
		{"templates/deepseek-ai-DeepSeek-R1-Distill-Qwen-32B.jinja", lcppTemplates + "deepseek-ai-DeepSeek-R1-Distill-Qwen-32B.jinja", "bbe594884b44d740667ee65a70bc8d333a565eab3d63ea59f291ea73ada84ba6"},
		{"templates/deepseek-ai-DeepSeek-V3.1.jinja", lcppTemplates + "deepseek-ai-DeepSeek-V3.1.jinja", "d9f5f351b276cf9e81d009db08830db7d38e94927aecd09a7beb43e2aafee94e"},
		{"templates/deepseek-ai-DeepSeek-V4.jinja", lcppTemplates + "deepseek-ai-DeepSeek-V4.jinja", "7bd4fbdf0c06cd7398ddb6913de6e4a5839b9d06569e74e5b2ec246b375ca9c9"},
		{"templates/GLM-4.6.jinja", lcppTemplates + "GLM-4.6.jinja", "8804f445c761b9f259e3c1126a579d481a22ca09b2a3d32bcc4eb91bc36e0301"},
		{"templates/GLM-4.7-Flash.jinja", lcppTemplates + "GLM-4.7-Flash.jinja", "d63ad536c3c81880043e22ec7fd08db42b4d8fb7c89c7138bc562bfa25281375"},
		{"templates/ibm-granite-granite-3.3-2B-Instruct.jinja", lcppTemplates + "ibm-granite-granite-3.3-2B-Instruct.jinja", "3c71df5f659987462c882bf9e295b597dc19902467a7312ea382c5896681bc02"},
		{"templates/inclusionai-ling-3.0-flash.jinja", lcppTemplates + "inclusionai-ling-3.0-flash.jinja", "b4ab3a1c8f748e6f874d9aea102333efe7ab82528e8ab81c2eb155851e8705c6"},
		{"templates/Kimi-K2-Instruct.jinja", lcppTemplates + "Kimi-K2-Instruct.jinja", "1d396d5b128cdb9b2a4ef73434fa08d31c75604a11daa77bcb4b622d32dddd41"},
		{"templates/Kimi-K3.jinja", lcppTemplates + "Kimi-K3.jinja", "4578103bf225f58d5b7ceb613ccc2ac8fe82b6707b7289211b3d4825e87806b3"},
		{"templates/LFM2.5-Instruct.jinja", lcppTemplates + "LFM2.5-Instruct.jinja", "f05bf4b967dc993bdc7a2fe6e43759ee218eb0eb340d68b063e1c4f8ad148176"},
		{"templates/meta-llama-Llama-3.2-3B-Instruct.jinja", lcppTemplates + "meta-llama-Llama-3.2-3B-Instruct.jinja", "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4"},
		{"templates/Mistral-Small-3.2-24B-Instruct-2506.jinja", lcppTemplates + "Mistral-Small-3.2-24B-Instruct-2506.jinja", "5b8f31f11198696548d544dbe424a3c1ef244d00a475f4e1bffb351fda085608"},
		{"templates/Qwen3-Coder.jinja", lcppTemplates + "Qwen3-Coder.jinja", "d287fb2edf144207f868ae1b282755dc19db2a3f1c5b3a3d57e9e5abffa98392"},

		// Publishers' own chat_template.jinja files.
		{"templates/nemotron3.jinja", "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/resolve/bf77c3174f68ad409e1c2aa60daeb46e32d1c606/chat_template.jinja", "ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862"},
		{"templates/seed-oss.jinja", "https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct/resolve/811c816cef800da6502fd2d8c6e2f133a62d8e91/chat_template.jinja", "3f9e0dc4adeb8032287d0129dc75b6298fee8698a52ab41e863dbc89929330d3"},
		{"templates/glm4.5.jinja", "https://huggingface.co/zai-org/GLM-4.5-Air/resolve/a24ceef6ce4f3536971efe9b778bdaa1bab18daa/chat_template.jinja", "44f815868bf02fa458dd2f741a338046f4bf45f398eb6d067766726b9d96cce3"},
		{"templates/minimax-m2.jinja", "https://huggingface.co/MiniMaxAI/MiniMax-M2/resolve/2a6104622dd83ee7e424e7d218736021a56745bd/chat_template.jinja", "86cd6e574dec52bf6d7e678c5b46ceb5223d68b3a1130bbbc09d0a2dc0909438"},
		{"templates/llama4.jinja", "https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/resolve/afd8e498c87bda51c7ea8ec68ea2f7c066e6340b/chat_template.jinja", "93c6a232af67e2b3bc9218179ec3fea5176ec88b2a4a4fb66e51feb2ef63c0bd"},
		{"templates/gemma4.jinja", "https://huggingface.co/google/gemma-4-E2B-it/resolve/4adf15748de9e1a0097b6274cee9c15836c41c37/chat_template.jinja", "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5"},

		{"configs/EXAONE-4.0-1.2B/config.json", "https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B/resolve/3abf2810673c7c0778df64a73c2d52eab32d91c4/config.json", "ad7066d57fbcd93591fa0c6bc96953a58c7b890c25e62f64721cedb023a7de8f"},
		{"configs/moondream2/config.json", "https://huggingface.co/vikhyatk/moondream2/resolve/adcbcd1a6d27fc19974b18dc128eb51ef6837879/config.json", "0cbd2e8acfcbb01899bc7d506a0ca3d3158645867775d4aa0e6070e0549856ae"},

		// A long technical document, prose, markup and code: the card and
		// history gates' prompts are its opening tokens. A text in one register
		// routes a mixture through fewer of its experts, which
		// TestStreamedHitsRunOnTheCard reads.
		{"text/go_spec.html", "https://raw.githubusercontent.com/golang/go/6e676ab2b809d46623acb5988248d95d1eb7939c/doc/go_spec.html", "42a4ff1c01efe8dc23eca4378b8fb03d76e9f2f079dab01298ffd74d8b0e3149"},
	}
}

func artifact(name string) (fetchable, bool) {
	for _, a := range artifacts() {
		if a.name == name {
			return a, true
		}
	}
	return fetchable{}, false
}
