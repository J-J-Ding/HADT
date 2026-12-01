# Evidence and allowed claims
- Horizon-conditioned retrieval -> shared query ablation, Table3 -> lower H96 loss in tested settings.
- Learned offsets -> fixed-offset ablation, Table3 -> lower H96 loss; sensitivity figure covers K/a choices.
- Sampled attention -> dense ablation, Table3 -> observed loss difference, not proof of noise suppression.
- Shared correction -> no-correction ablation, Table3 and event-error figure -> H96 loss/event-error effect; no universal H720 improvement claim.
- Noncrossing head -> positive-gap construction; independent-head ablation -> ordering guarantee and rare unconstrained crossings; not a consistent accuracy gain or calibration guarantee.
- Forecast performance -> Tables1/2 -> 25/28 pinball wins and lowest horizon-averaged NIS on seven benchmarks; not a causal explanation of baseline failure.
