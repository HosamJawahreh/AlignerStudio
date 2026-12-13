export type ClinicalReviewState =
  | "NOT_REVIEWED"
  | "REVIEW_REQUIRED"
  | "REVIEW_IN_PROGRESS"
  | "REVIEW_COMPLETED"
  | "REVIEW_OUTDATED"
  | "BLOCKED";

export interface ClinicalReviewFinding {
  finding_id: string;
  version_id: string;
  stage_id: string;
  stage_index: number | null;
  kind: "collision" | "contact" | "proximity";
  tooth_a: string;
  tooth_b: string;
  measurement_mm: number | null;
  source: "automated_validation";
  explanation?: string;
}

export interface ClinicalReviewHistoryEntry {
  review_id: string;
  version_id: string;
  state: "IN_PROGRESS" | "COMPLETED";
  started_at: string;
  reviewed_at: string | null;
  reviewed_finding_ids: string[];
  completed_at: string | null;
  acceptance: {
    accepted_by: "doctor";
    accepted_at: string;
    reviewed_version_id: string;
    statement: string;
  } | null;
}

export interface ClinicalReviewSnapshot {
  state: ClinicalReviewState;
  current_version_id: string;
  current_staging_id: string | null;
  automated_findings: ClinicalReviewFinding[];
  doctor_reviewed_findings: ClinicalReviewFinding[];
  current_review: ClinicalReviewHistoryEntry | null;
  history: ClinicalReviewHistoryEntry[];
  blockers: string[];
  warnings: ClinicalReviewFinding[];
  can_start: boolean;
  can_mark_findings_reviewed: boolean;
  can_complete: boolean;
  session_id: string;
  session_status: string;
  validation_state: string;
  clinical_acceptance: false;
  clinical_validation: "NOT_ESTABLISHED";
}
