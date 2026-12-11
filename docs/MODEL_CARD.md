# QueueMind Model Card

## Intended use

QueueMind is an academic prototype for exploring queue observation, short-horizon arrival estimates, deterministic queue simulation, and counter-planning scenarios. It is not a production operations system and is not validated for live campus decisions.

## System components

- **Video observation (optional local/private worker):** person-only detection, anonymous IoU tracking, a calibrated queue-region polygon, and virtual entry/service-line crossing events.
- **Arrival estimation:** horizon-specific HistGradientBoostingRegressor models use leakage-aware features. A past-three-observation baseline is evaluated alongside them.
- **Queue simulation:** deterministic queue evolution uses the configured service capacity and observed or explicitly synthetic demand assumptions.
- **Counter planning:** selects the smallest tested counter count that meets the configured target wait.

These components have different evidence sources. A detected line crossing is not proof of a completed transaction, and configured service time is not measured service speed.

## Data and evaluation

The public demo uses labelled synthetic data. Forecast metrics are calculated on chronologically held-out synthetic observations; they do not establish accuracy on real campus demand. Real-video count accuracy is reported only when manually labelled ground truth is supplied. Without labels, it must remain unmeasured.

## Limitations and risks

- Synthetic evaluation may not represent real arrival patterns, service times, holidays, or campus events.
- Short video clips may not provide enough entry events to estimate future demand reliably.
- Occlusion, camera angle, frame skipping, and ROI calibration can affect detections and tracking.
- IoU tracking can lose anonymous track continuity in crowded scenes.
- Counter recommendations are scenario outputs, not operational guarantees.

Do not describe synthetic forecasts as measured campus forecasts or claim real-world accuracy without a suitable labelled evaluation.

## Privacy and responsible use

QueueMind is designed to count people, not identify them. It does not require face recognition or biometric identification. Use only footage for which permission has been obtained. Review institutional privacy, retention, access-control, and deployment requirements before any real CCTV use. Keep worker tokens and other credentials in private deployment secrets; never commit them.

## Reproducibility

Install the dependencies from `requirements.txt`, then run:

```bash
python -m pytest -q
streamlit run app.py
```

Optional video analysis requires the separately documented vision dependencies and authorized local/private-worker configuration.
