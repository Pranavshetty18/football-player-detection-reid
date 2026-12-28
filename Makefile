PYTHON ?= python3

.PHONY: test evaluate sweep example video-deps demo

test:            ## run the test suite (stdlib + pytest only)
	$(PYTHON) -m pytest -q

evaluate:        ## synthetic ablations: full vs no-appearance / no-stitching / no-low-stage
	$(PYTHON) -m scripts.evaluate

sweep:           ## regenerate docs/ablations.md from an actual parameter sweep
	$(PYTHON) -m scripts.sweep --out docs/ablations.md

example:         ## smallest end-to-end run, no video or downloads
	$(PYTHON) examples/track_synthetic.py

video-deps:      ## heavy deps for real footage only (ultralytics + opencv)
	$(PYTHON) -m pip install -r requirements-video.txt

demo:            ## synthetic clip -> annotated video (needs opencv: make video-deps)
	$(PYTHON) -m scripts.make_sample_video --out sample.mp4
	$(PYTHON) -m scripts.run_video sample.mp4 --out tracked-sample.mp4 --detector blob --summary-json summary.json
