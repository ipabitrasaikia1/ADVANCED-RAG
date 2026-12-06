export type Role =
  | "general_counsel"
  | "corporate_counsel"
  | "litigation_counsel"
  | "compliance_officer"
  | "paralegal";

export type CollectionName =
  | "general"
  | "contracts"
  | "litigation"
  | "compliance"
  | "ip";

export type AccessStatus = "ok" | "role_restricted" | "no_accessible_results";
export type RetrievalType = "hybrid_rag" | "sql_rag";

export interface UserIdentity {
  username: string;
  display_name: string;
  role: Role;
  matters: string[];
  accessible_collections: CollectionName[];
}

export interface LoginResponse {
  access_token: string;
  token_type: "bearer";
  user: UserIdentity;
}

export interface SourceCitation {
  source_document: string;
  section_title: string;
  collection: CollectionName;
}

export interface ChatResponse {
  answer: string;
  sources: SourceCitation[];
  retrieval_type: RetrievalType;
  role: Role;
  access_status: AccessStatus;
}

export interface ChatMessage {
  id: string;
  sender: "user" | "assistant";
  text: string;
  response?: ChatResponse;
  error?: string;
}

export interface DemoAccount {
  username: string;
  password: string;
  display_name: string;
  role: Role;
  matters: string[];
}

export const DEMO_ACCOUNTS: DemoAccount[] = [
  {
    username: "gc.sharma",
    password: "demo@123",
    display_name: "General Counsel",
    role: "general_counsel",
    matters: ["*"],
  },
  {
    username: "adv.rao",
    password: "demo@123",
    display_name: "Corporate Counsel (Falcon deal team)",
    role: "corporate_counsel",
    matters: ["MTR-017"],
  },
  {
    username: "adv.nair",
    password: "demo@123",
    display_name: "Corporate Counsel (Meridian team)",
    role: "corporate_counsel",
    matters: ["MTR-031"],
  },
  {
    username: "adv.khan",
    password: "demo@123",
    display_name: "Litigation Counsel (Meridian + NovaGen)",
    role: "litigation_counsel",
    matters: ["MTR-031", "MTR-044"],
  },
  {
    username: "adv.iyer",
    password: "demo@123",
    display_name: "Litigation Counsel (NovaGen only)",
    role: "litigation_counsel",
    matters: ["MTR-044"],
  },
  {
    username: "comp.deshpande",
    password: "demo@123",
    display_name: "Compliance Officer (Harbor team)",
    role: "compliance_officer",
    matters: ["MTR-023"],
  },
  {
    username: "comp.bose",
    password: "demo@123",
    display_name: "Compliance Officer (no matters)",
    role: "compliance_officer",
    matters: [],
  },
  {
    username: "para.sneha",
    password: "demo@123",
    display_name: "Paralegal (assigned to Falcon)",
    role: "paralegal",
    matters: ["MTR-017"],
  },
];
