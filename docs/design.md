# How one answer is produced

The **Thinker** is the original Qwen3 model with frozen weights. The **Writer**
is that same model plus small trainable low-rank matrix updates (LoRA).
A single conversation has one cache of attention keys and values, the model's
stored representation of earlier tokens. Switching never rebuilds that history.

## The boundary predicts the next token

[ModeTracker](../chained_transformer/modes.py) reads each input token before selecting
the weights that predict the next token. Training and generation both feed it the
tokenizer's pieces, preserving state across pieces.

| Text just read | Who predicts next |
|---|---|
| User prompt, assistant header, reasoning | Thinker |
| First assistant `</think>` | Writer |
| Opening fence through its line break, or `<tool_call>` | Thinker |
| Closing fence through its line break, or `</tool_call>` | Writer |
| Turn end | Thinker |

An opening fence is proposed by the Writer. It cannot know the future. Three or
more backticks or tildes start a fenced line. A matching run at least as long on
a line by itself closes it. Inline snippets and equations stay with the Writer.
A token spanning a boundary cannot be split. The mode after its last character
controls the next prediction. Prompts use Qwen3's user and assistant markers with
thinking enabled. This project does not support arbitrary chat templates.

[Session](../chained_transformer/generate.py) processes the prefix once and appends
one token per step. It checks the identity and length of the cache after each call.
Later base predictions can depend on earlier Writer states. In particular, a second
turn here keeps the entire first turn, including its reasoning. That tests cache
continuity and differs from reformatting a conversation that drops prior reasoning.

## What is learned

[Writer](../chained_transformer/model.py) wraps selected linear layers. Each update
is a down projection followed by an initially zero up projection, with scale one.
The default changes the attention query and output projections plus three feed-forward
projections. `mlp` uses only the latter. `all` adds attention keys and values.
The base control bypasses the update. A mixed forward pass computes an update and
selects it only at active positions. Counters distinguish module calls from active
positions. A batch can mix reasoning and prose. Each row has its own tracker.
Run one batch at a time because the layers share a routing mask. Activation
checkpointing saves that mask for each layer and restores it during backward
recomputation.

[Pairs](../chained_transformer/data.py) provide the user prompt, inner reasoning,
original and revised answers. The renderer surrounds the reasoning with Qwen3 tags
and standard newlines. Keep the recorded inner text verbatim. The chosen and rejected
answers share one encoded prefix. Reject empty reasoning, injected chat markers,
altered fenced blocks or tool calls, lost required strings and cross-split tasks.
These checks do not verify source rights, semantic equivalence or duplicate paraphrases.

[Training](../chained_transformer/train.py) learns the revised prose. The supervised
objective never asks the model to reproduce rejected wording. Optional direct
preference optimization uses the difference in sequence log probabilities relative
to the frozen base. Unchanged pairs still use supervision.

Replay rewards predicting preserved tokens. The KL penalty discourages drifting from
the base distribution on those tokens. Both use the revised context and average
separately over protected spans after the handoff and over initial reasoning.
Only Plain needs the initial reasoning term. Writer has no active weights there.
After the handoff, even frozen computations can carry gradients back to earlier
Writer choices. This distinction keeps long reasoning from diluting the code signal.

Supervised training uses one trainable forward pass per row. With KL enabled,
a frozen pass supplies reference states. The output layer scores at most 128
positions at once and recomputes those scores during backward. Preference training
also keeps a graph for the rejected answer and needs its own memory check.

[The runner](../chained_transformer/__main__.py) shuffles rows by seed, accumulates
gradients over a configurable number of examples and reports development loss on
revised prose each epoch. [Comparison](../evals/compare.py) reloads one checkpoint
at a time. [Runtime](../chained_transformer/runtime.py) maps the four conditions to
weights and routing and identifies reusable predictions.
