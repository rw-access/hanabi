# Two-player Hanabi training and transfer

Improve the two-player recurrent policy's self-play and its ability to cooperate with unfamiliar partners. The deployable inference asset must stay below 1,500,000 bytes. The current browser build takes 274,565 parameters and 1,098,268 bytes. Keep the existing game release as the comparison point.

Run a lower-rate self-play continuation from the released weights. Separately continue the same network with one learning seat against a mix of fixed policies and with two learning seats in self-play. The mix includes literal and positional heuristics and independently trained recurrent players. The learning seat sees its normal observation and retains its own recurrent state. Partner identity and parameters are available to the training environment only. Fixed recurrent seats keep their own memory and reset it on a new deal.

Use new deals at validation root `8614551` and select checkpoints before opening the self-play test at root `8614552`. Select mixed policies using self-play and both seat orders with training families. Evaluate the selected candidates alongside the released actor on the same fresh deals and separate reserved partner families. Published neural policies stay out of training and selection. Track mean score, perfect games, fuse-outs, and paired intervals in both seat orders. Evaluate a separate planning teacher with a larger inference budget and use its training labels only if it improves the matched validation result.

On a separate 512-deal test panel at root `8614564`, pair each finalist with the released actor in both seat orders. Use the browser's Casual last-fuse rule for each seat and compare with two released actors. This checks whether a changed convention affects compatibility with the model already in use.

Replicate the balanced finalist's raw self-play result on another 2,048 matched test decks at root `8614567`. Compare with the same incumbent and keep the balanced weights frozen.

Use 1,024 more test decks at root `8614568` to compare the incumbent, Balance and Transfer in self-play with the browser's Casual last-fuse guard active for both seats.

Compare the frozen self-play continuation directly with Balance and the incumbent on test root `8614571`. Test the continuation and Balance against the same published partners on the independent partner root `8621308` with identical Casual guards.

Screen an optional binary16 ensemble of the self-play and balanced finalists if they are distinct. Freeze one of three logit weightings on validation root `8614565` only if it gains at least 0.05 points over the float32 self-play finalist with no additional fuse-outs. Confirm a qualifying mixture on test root `8614566`.

Pack the validated 128-unit self-play continuation and Balance in two binary16 weight banks. Compare each decoded actor with its original on 1,024 fresh self-play decks at root `8614577`.

If there is time after the final pure run, continue the balanced policy with a wider fixed recurrent roster and stronger self-play regularization. Keep the checkpoint only if it gains at least 0.30 mean points across that validation roster while staying within 0.25 self-play points and one fuse-out of the incumbent on the same validation decks. Use a separate 128-deal partner test at root `8621308` for a qualifying checkpoint when time permits.

If the expanded search around Balance can supply new training tapes, fit one student from Balance with the original policy as a regularizer. On 512 validation decks at root `8614569`, require a 0.05 self-play gain, no additional fuse-outs and a training-roster mean within 0.15 points of Balance. Use test root `8614570` only for a qualifying student.

If ordinary imitation plateaus, compare one ranking loss on the same training and validation decks. At intervention turns, train the teacher's chosen move to outrank the actor's original choice by 0.20 logit units while regularizing the full action distribution. Use the same qualification criteria.

Use the remaining GPU time to test width 152 inside the 1.5 MB budget, starting with the pure continuation's action logits preserved by construction. Require a 0.05 validation gain and no additional fuse-outs at root `8614572` before opening test root `8614573`. This experiment uses a browser inference configuration with the expanded width.

Apply the same width expansion to Balance for a final mixed fit. From the saved validation checkpoints, freeze the highest training-roster mean among students that gain at least 0.25 points and stay within 0.12 self-play points and one fuse-out of the warmed-up Balance on the same decks. Use the independent partner panel at root `8621308` if the student qualifies in time.

For a qualifying wider mixed student, compare it directly with the compact Balance actor on 2,048 fresh self-play decks at root `8614578`.

Confirm that each compact checkpoint exports through the existing browser weight format and passes a browser inference replay before treating it as a release candidate. Record the difference between the current model's self-play and mixed scores before choosing which candidate to keep.

For variants, prototype the six-suit rules in a separate evaluator. Check which cards each clue touches and what each seat can observe. Compare a shared policy that receives the variant's rule masks and copy counts with variant-specific policies. Existing five-color checkpoints have fixed input and move dimensions.
