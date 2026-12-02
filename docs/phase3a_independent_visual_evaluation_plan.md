# Independent visual evaluation readiness — VinDr-CXR as an evaluation-only source (PILOT_ONLY planning document)

Status: **NOT_AVAILABLE** on the host and **NOT_DOWNLOADED**. Nothing here
was executed; no dataset was downloaded and the data protocol was not changed.
Facts about VinDr-CXR were taken from the PhysioNet record (v1.0.0) and the
Scientific Data paper on 2026-12-02; they are re-verified after access.

## 1. Why an independent source is needed

Every Phase-3A number is agreement with report-derived references (the
CheXpert labeler on MIMIC reports). That measures report agreement; it cannot
establish that the model reads the image. An evaluation-only dataset with
radiologist labels made directly on the image would supply an independent
visual reference for a limited set of observations.

## 2. Access and license

| item | fact (source: PhysioNet record) | consequence |
|---|---|---|
| access | credentialed PhysioNet users only; the data-use agreement must be signed | the user (credential holder) must request access and sign; the agent cannot |
| training | CITI "Data or Specimens Only Research" course | part of the user's credential |
| license | PhysioNet Credentialed Health Data License 1.5.0 with a matching DUA | research use under the DUA; no redistribution; derived files stay on the host under the same terms |
| footprint | DICOM; test set 31.3 GB, training set 161 GB (paper) | the 3,000-image test set alone is sufficient for evaluation |

Required before any use: explicit user approval to download (test set only),
confirmation that the host credential covers it, and a change to the data
protocol by the user.

## 3. Dataset structure

| item | fact |
|---|---|
| origin | retrospective chest radiographs from two hospitals in Hanoi (2018–2020), 7 scanner vendors |
| released | 18,000 postero-anterior (PA) chest X-rays: training set 15,000 (10,606 normal / 4,394 abnormal), test set 3,000 (2,052 normal / 948 abnormal) |
| selection | AP, lateral and paediatric images of the raw pool (≥ 100,000) were removed with a CNN classifier; all released images are PA |
| size | median 2,788 × 2,446 px (train), 2,748 × 2,394 px (test) |
| patients | NOT stated on the record or in the paper body; no patient identifier is documented among the released fields — to be verified after access |
| labels | 22 local findings with bounding boxes (training set only) + 6 image-level diagnoses: 28 labels per image, encoded 1 / 0 |
| annotation | 17 radiologists (≥ 8 years of experience). Training set: each image labelled independently by 3 radiologists, all three annotation sets released (`rad_id`). Test set: 3 independent annotations, then 2 senior reviewers resolved disagreements; only the 5-radiologist consensus is released |
| agreement statistics | not reported in the paper body (no kappa) |

Image-level diagnoses (6): Lung tumor, Pneumonia, Tuberculosis, Other
diseases, COPD, No finding. Local findings (22): Aortic enlargement,
Atelectasis, Cardiomegaly, Calcification, Clavicle fracture, Consolidation,
Edema, Emphysema, Enlarged PA, ILD, Infiltration, Lung cavity, Lung cyst,
Lung opacity, Mediastinal shift, Nodule/Mass, Pulmonary fibrosis,
Pneumothorax, Pleural thickening, Pleural effusion, Rib fracture, Other
lesion.

Training-set prevalence (majority of the 3 radiologists): No finding 70.7 %,
Other diseases 26.7 %, Aortic enlargement 15.7 %, Cardiomegaly 12.1 %,
Pulmonary fibrosis 6.8 %, Pleural thickening 5.9 %, Pleural effusion 4.2 %,
Lung opacity 3.7 %, Tuberculosis 3.2 %, Pneumonia 3.1 %, Nodule/Mass 2.7 %;
Edema 1 image, Clavicle fracture 1 image, COPD 7 images.

## 4. Mapping to the FactRoute observation ontology

| FactRoute observation | VinDr-CXR label | mapping | support (train prevalence) |
|---|---|---|---|
| cardiomegaly | Cardiomegaly | direct (local finding) | 12.1 % |
| lung_opacity | Lung opacity | direct | 3.7 % |
| lung_lesion | Nodule/Mass | partial (Lung cavity / cyst / Other lesion not included) | 2.7 % |
| pleural_effusion | Pleural effusion | direct | 4.2 % |
| pneumothorax | Pneumothorax | direct | not extracted here (paper's Table) |
| consolidation | Consolidation | direct | not extracted here (paper's Table) |
| atelectasis | Atelectasis | direct | not extracted here (paper's Table) |
| edema | Edema | direct but unusable | 1 training image |
| enlarged_cardiomediastinum | Aortic enlargement (+ Mediastinal shift) | partial: different concept (aorta vs mediastinum) | 15.7 % |
| fracture | Rib fracture + Clavicle fracture | partial (MIMIC "fracture" = any fracture) | not extracted here |
| pleural_other | Pleural thickening | partial | 5.9 % |
| pneumonia | Pneumonia (image-level diagnosis) | direct, different instrument (impression, not a finding) | 3.1 % |
| no_finding | No finding (image-level) | direct | 70.7 % |
| support_devices | — | **unmappable** | — |

Unmapped VinDr categories (no FactRoute observation): Calcification,
Emphysema, Enlarged PA, ILD, Infiltration, Lung cavity, Lung cyst,
Mediastinal shift, Pulmonary fibrosis, Other lesion, Lung tumor,
Tuberculosis, Other diseases, COPD. An image with such a finding is abnormal
but carries no FactRoute label for it.

## 5. Explicit-negative interpretation — the central caveat

The image-level labels are binary (1 / 0). Neither the record nor the paper
states that a 0 is an explicit "absent" judgement by the radiologist; the
training-set reference is a majority over three annotators who marked what
they saw. Therefore:

* a 0 means "not reported as present by the (majority of the) annotators";
  it is NOT the same object as a labeler-recognised negated mention;
* unmapped and unannotated categories are never read as negative;
* before any 0 is used as a negative reference, a small human check (e.g.
  100 images stratified over 0-labels of the mapped observations, read by a
  qualified radiologist or the user) must estimate how often "0" coincides
  with "explicitly judged absent". Until then: reference_negative is
  `NOT_VERIFIED`;
* the test set's 0-labels (5-radiologist consensus) are stronger than the
  training set's majority-of-3 labels.

## 6. View compatibility

All released images are PA. MIMIC-CXR in this project is 52 % AP; MedGemma
sees both views in MIMIC training. An external result on VinDr-CXR is a
PA-only result and must be compared with the PA subset of MIMIC validation,
not with all of it. The view selection itself was done by a CNN classifier,
so a small fraction of non-PA images may remain.

## 7. What VinDr-CXR can and cannot evaluate

* **External visual classification** — YES: the fact-QA interface (candidate
  scoring of YES / NO / UNCERTAIN against the image) can be scored against
  the consensus labels of the 3,000-image test set for the directly mapped
  observations (cardiomegaly, lung opacity, lung lesion, pleural effusion,
  pneumothorax, consolidation, atelectasis, pneumonia, no_finding). Cost at
  the Phase-3A rate (0.27 s per question): about 9 questions × 3,000 images ≈
  2 GPU-h per checkpoint.
* **External free-form report generation** — NO: VinDr-CXR has no reports.
  CheXbert-style agreement or NLG metrics cannot be computed. (An external
  report-generation evaluation would need CheXpert or PadChest reports, which
  are not independent of the labeler problem.)
* **Calibration / threshold selection** — NO: evaluation only; nothing is
  tuned on VinDr-CXR. The 15,000-image training set could serve to measure
  label noise (three annotation sets) — not to train.
* **Training the weakly supervised method on VinDr-CXR** — NOT intended.

## 8. Pretraining overlap

MedGemma's training mixture is not public in detail; MedGemma 1.5 is reported
to include de-identified chest X-ray datasets such as MIMIC-CXR and CheXpert.
Whether VinDr-CXR is part of it is unknown. If it is, zero-shot performance on
VinDr-CXR is not evidence of generalisation beyond pre-training. The model
card must be checked after access; until then the limitation is stated with
every result. The same limitation applies to MIMIC-CXR itself.

## 9. Protocol sketch (to be preregistered after access is granted)

1. Download the test set only (user approval, DUA); convert DICOM → PNG with
   documented windowing; record the conversion and file hashes.
2. Build an evaluation manifest (`dataset: vindr_cxr`, split `test`, labels =
   consensus 1 / 0, `explicit_labels` only for the mapped observations after
   the human check of §5; all other cells unknown).
3. Score the fixed fact questions of the mapped observations with the
   pretrained model and the pilot checkpoint; report AUROC / AUPRC / accuracy
   per observation with image-level (not patient-level) intervals, positive
   and negative reference strata, and the PA-only MIMIC comparison.
4. Compare with the report-derived numbers of the same observations on
   MIMIC validation: a divergence is itself the finding (report agreement vs
   visual correctness).

## 10. The pending parser audit, and how to estimate recall

The 100-mention audit sample drawn in Phase 2 (50 negated / 40 present / 10
uncertain mentions) is still awaiting a human reviewer. Reviewing extracted
mentions alone yields precision of the rule parser but cannot reveal
**missed** mentions, so recall needs a different design: a stratified sample
of complete sentences or whole reports (e.g. 100 reports: 40 with a present
finding, 30 with a negation, 20 with a hedge, 10 with no finding; drawn from
the training split with a fixed seed) in which the reviewer marks every
mention of the 14 observations with its polarity, without seeing the parser
output. Parser recall and precision are then computed against that marking.
No artificial annotations are generated; the marking is human work the user
or a qualified reviewer must do. Until both audits exist, every parser-derived
quantity stays labelled "unaudited instrument".
