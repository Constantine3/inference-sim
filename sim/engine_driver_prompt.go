package sim

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/metrics"
)

// publishedCounter reads the same samples as Metrics without materializing
// every histogram on each router scrape. An engine with asynchronous KV loads
// can publish a lookup before the request first runs in a driver batch.
type publishedCounter interface {
	PublishedCounter(family, source string) float64
}

// readPromptCounters reads the two groups independently. In particular the
// cached total can lag the sum by source until the first output arrives.
func readPromptCounters(value func(family, source string) float64) PromptCounters {
	const prompt = "vllm:prompt_tokens_by_source"
	const cached = "vllm:prompt_tokens_cached_by_source"
	return PromptCounters{
		Available:          true,
		PrefixCacheQueries: int64(value("vllm:prefix_cache_queries", "")),
		PrefixCacheHits:    int64(value("vllm:prefix_cache_hits", "")),
		LocalCompute:       int64(value(prompt, "local_compute")),
		LocalCacheHit:      int64(value(prompt, "local_cache_hit")),
		ExternalKVTransfer: int64(value(prompt, "external_kv_transfer")),
		Cached:             int64(value("vllm:prompt_tokens_cached", "")),
		CachedBySource: metrics.CacheHits{
			Device:              int64(value(cached, "device")),
			Host:                int64(value(cached, "host")),
			Disk:                int64(value(cached, "disk")),
			P2P:                 int64(value(cached, "p2p")),
			ExternalUnspecified: int64(value(cached, "external_unspecified")),
		},
	}
}

// A group publishes a sample per rank for each source. A rank endpoint's
// families contain just its own samples.
func scrapedPromptCounters(m engine.Metrics) PromptCounters {
	if _, ok := m.Family("vllm:prompt_tokens_by_source"); !ok {
		return PromptCounters{}
	}
	return readPromptCounters(func(name, source string) float64 {
		f, _ := m.Family(name)
		var sum float64
		for _, s := range f.Samples {
			if s.Labels["source"] == source {
				sum += s.Value
			}
		}
		return sum
	})
}

// recordPromptStep publishes the batch's first lookups and accounts for the
// prompts that produced their first token. The scheduled length reflects any
// truncation by the engine. A push-model prefill leg computes its first token
// in the final prompt chunk but only the decode leg sends it to the client.
func (d *EngineDriver) recordPromptStep(b engine.Batch, firsts map[string]bool) {
	p := &d.prompt
	if l, ok := d.pendingLookups[b.ID]; ok {
		delete(d.pendingLookups, b.ID)
		p.PrefixCacheQueries += l.QueryTokens
		p.PrefixCacheHits += l.Hits.Device
		p.CachedBySource.Add(l.Hits)
	}
	for _, s := range b.Reqs {
		r := d.reqs[s.ID]
		if r == nil || r.remote {
			continue // already dropped, or counted on the peer
		}
		prefilled := r.prefillLeg && s.Computed < s.PromptLen && s.Computed+s.Tokens >= s.PromptLen
		if firsts[s.ID] || prefilled {
			hits := d.Metrics.Requests[s.ID].CacheHits
			external := hits.External()
			p.LocalCompute += int64(s.PromptLen) - hits.Device - external
			p.LocalCacheHit += hits.Device
			p.ExternalKVTransfer += external
			p.Cached += hits.Device + external
		}
	}
}
