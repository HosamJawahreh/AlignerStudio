/** Presentation of an FV-04 CAD document. Model classes are not clinical identity. */

export interface Fv04CadDocument {
  fdi_assigned: boolean;
  clinical_identity: string;
  semantic_identity_state: string;
  review_state: string;
  selected_instance_ids: readonly string[];
  highlighted_instance_ids: readonly string[];
  visibility: Readonly<Record<string, boolean>>;
  instances: readonly {
    instance_id: string;
    raw_model_class: number | null;
    fdi: null;
    clinical_axes: string;
  }[];
}

export interface Fv04Presentation {
  selectedInstanceIds: readonly string[];
  highlightedInstanceIds: readonly string[];
  visibility: Readonly<Record<string, boolean>>;
  clinicalIdentity: "NOT_ESTABLISHED";
  fdiAssigned: false;
  reviewState: "MODEL_PREDICTION";
  semanticIdentityState: "REQUIRES_REVIEW";
}

export function presentationFromCadDocument(document: Fv04CadDocument): Fv04Presentation {
  if (document.fdi_assigned || document.clinical_identity !== "NOT_ESTABLISHED") {
    throw new Error("Clinical tooth identity is not established.");
  }
  if (document.instances.some((instance) => instance.fdi !== null)) {
    throw new Error("Model class IDs are not FDI numbers.");
  }
  if (document.instances.some((instance) => instance.clinical_axes !== "NOT_AVAILABLE")) {
    throw new Error("Clinical axes are not available.");
  }
  if (
    document.review_state !== "MODEL_PREDICTION" ||
    document.semantic_identity_state !== "REQUIRES_REVIEW"
  ) {
    throw new Error("Semantic identity requires review.");
  }
  return {
    selectedInstanceIds: document.selected_instance_ids,
    highlightedInstanceIds: document.highlighted_instance_ids,
    visibility: document.visibility,
    clinicalIdentity: "NOT_ESTABLISHED",
    fdiAssigned: false,
    reviewState: "MODEL_PREDICTION",
    semanticIdentityState: "REQUIRES_REVIEW",
  };
}
