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
positions. One session runs at a time. Concurrent calls and gradient checkpoint
recomputation are outside this implementation.

[Pairs](../chained_transformer/data.py) provide the user prompt, inner reasoning,
original and revised answers. The renderer surrounds the reasoning with Qwen3 tags
and standard newlines. Keep the recorded inner text verbatim. The chosen and rejected
answers share one encoded prefix. Reject empty reasoning, injected chat markers,
altered fenced blocks or tool calls, lost required strings and cross-split tasks.
These checks do not verify source rights, semantic equivalence or duplicate paraphrases.

[Training](../chained_transformer/train.py) uses prose targets for both methods.
The supervised objective learns the revision. Direct preference optimization (DPO)
rewards the revision relative to the original, using the frozen base as reference.
An unchanged pair uses supervised learning. Replay and the optional KL penalty cover
the original assistant response, including thinking and code. These auxiliary losses
are separate from the prose objective. Gradients can pass through later frozen
computations to earlier Writer choices. One row is one optimizer step. Long contexts
can exhaust memory because the losses materialize vocabulary scores.

[The runner](../chained_transformer/__main__.py) trains the two adapters from the
same initialization, saves only trainable weights, and reloads the checkpoints for
[the four conditions](experiment.md). [Runtime](../chained_transformer/runtime.py)
owns that mapping. Checks cover cached versus full predictions, bypassed controls,
frozen prefixes, save and reload, protected content and blinded grading.
