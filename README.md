# Predicting peri-implant bone loss during maintenance through continual MedGemma clinical inference

**CREDO** · Continual REcalibration for Delayed Outcomes

At a maintenance visit, a clinician can see the latest radiograph and the history of an implant. The next measurement of bone loss may be months away. CREDO studies how much that history reveals about progression over the coming year.

The endpoint combines three outcomes. An implant reaches the endpoint when marginal bone loss reaches 2 mm relative to the 12-month post-loading reference film, the implant is lost, or peri-implantitis requires surgical rescue.

---

**At the index visit**

The MedGemma vision tower encodes the most recent available periapical radiograph. A twelve-layer encoder reads the ordered maintenance record, including probing depths at six sites, bleeding, tissue measurements, prosthetic characteristics and intervals between visits. Where a crevicular fluid sample is available, the model also receives IL-1β and MMP8 concentrations normalized by total protein.

**Over the next eight quarters**

Each output describes the probability of an event during one three-month period, conditional on reaching that period without an event. The first four periods determine the annual risk. An implant observed for eight event-free months contributes two complete quarters to the training objective. Its annual outcome remains unknown.

**As follow-up accumulates**

Quarterly training updates the trajectory encoder and low-rank attention adapters in the final four vision blocks. A separate analysis examines how site calibration changes as outcomes become available. The two schedules let researchers distinguish changes in discrimination from changes in how closely estimated risks match observed event rates.

---

**Study population**

| Cohort | Implants | Role |
| --- | ---: | --- |
| Retrospective sites A, B and C | 2,720 | Five-fold development analysis grouped by patient |
| Retrospective site D | 520 | External evaluation after fitting |
| Prospective silent window | 312 | Assessment before scores were visible to clinicians |
| Prospective open window | 292 | Assessment while scores could influence care |

The prospective windows are analyzed separately because clinical decisions in the open window can change the outcome being measured. Implant-level analyses use one designated visit per implant. Workload measures count scored maintenance cycles.

**Research materials**

The `code` directory contains the training and statistical analysis software. The study entry point is `credo.study`, the training schedule is in `schedule.yaml`, and `credo/exports.py` defines the local table layout. Analyses cover discrimination, calibration, decision benefit, competing risks and the timing of clinical review.

Clinical records and radiographs remain with the participating services under controlled access. The study software accepts de-identified records and locally supplied model weights. Model sources and licensing information are listed in `NOTICE`.
