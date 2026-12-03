"""Concurrent single-image requests; isolated mutable state, shared weights."""
import copy
from concurrent.futures import ThreadPoolExecutor


class SingleImageWorkers:
    def __init__(self, reviewer, workers):
        if workers not in (1, 2, 4, 8):
            raise ValueError('Unsupported visual worker count')
        self.torch = reviewer.torch
        self.workers = workers
        model = reviewer.model
        model.rope_deltas = None
        shared = {id(t): t for t in list(model.parameters()) + list(model.buffers())}
        self.models = [model] + [copy.deepcopy(model, shared.copy()) for _ in range(workers - 1)]
        self.processors = [reviewer.processor] + [copy.deepcopy(reviewer.processor) for _ in range(workers - 1)]
        for other in self.models[1:]:
            if not all(x.data_ptr() == y.data_ptr() for x, y in zip(model.parameters(), other.parameters())):
                raise RuntimeError('Weights were duplicated')
        self.streams = [self.torch.cuda.Stream() for _ in range(workers)]
        self.torch.cuda.synchronize()
        self.executor = ThreadPoolExecutor(max_workers=workers)

    def infer(self, worker, image, prompt):
        processor = self.processors[worker]
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt + ' Return only one JSON object, no markdown.'}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        with self.torch.cuda.stream(self.streams[worker]), self.torch.inference_mode():
            inputs = processor(text=[text], images=[image], return_tensors='pt').to('cuda')
            output = self.models[worker].generate(**inputs, max_new_tokens=512, do_sample=False)
            self.streams[worker].synchronize()
            return processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    def map(self, requests):
        """Return raw output or Exception per request in original input order.

        No database or evidence writes occur in threads. All workers finish before
        the caller may run a serial fallback using the original model wrapper.
        """
        def run(worker):
            results = []
            for index in range(worker, len(requests), self.workers):
                try:
                    result = self.infer(worker, *requests[index])
                except Exception as exc:
                    result = exc
                results.append((index, result))
            return results
        futures = [self.executor.submit(run, w) for w in range(min(self.workers, len(requests)))]
        results = [pair for future in futures for pair in future.result()]
        return [result for _, result in sorted(results)]

    def close(self):
        self.executor.shutdown(wait=True)
