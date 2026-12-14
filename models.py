"""Pydantic schemas (structured output) used throughout the agent."""

from enum import Enum

from pydantic import BaseModel, Field


class ConfidenceTag(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class HiringOutlook(str, Enum):
    FAVOURABLE = "favourable"
    COMPETITIVE = "competitive"
    HARD_TO_FILL = "hard_to_fill"


class ParsedRequest(BaseModel):
    """What the intake node extracts from the user's request."""

    role: str = Field(description="Job role, e.g. 'Data Analyst'")
    location: str = Field(description="Location, e.g. 'Bangalore' or 'Texas'")
    seniority: str | None = Field(default=None, description="Seniority if mentioned, e.g. 'senior'")
    remote: str | None = Field(default=None, description="Remote/on-site if mentioned")
    currency: str | None = Field(default=None, description="Currency preference, e.g. 'USD', 'GBP', 'INR'")
    is_clear: bool = Field(description="True if role and location are unambiguous enough to search")
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 short clarifying questions when unclear, else empty",
    )


class SearchPlan(BaseModel):
    """The plan for how to search for postings."""

    title_variants: list[str] = Field(
        description="2-5 job title variants to search, e.g. ['Data Analyst', 'Data Analysis']"
    )
    location: str = Field(description="Resolved location string to search in")
    max_days_old: int = Field(default=30, description="Only postings this many days old or newer")
    target_postings: int = Field(default=50, description="How many postings we want to collect")


class JobPosting(BaseModel):
    """A single normalized job posting."""

    id: str
    title: str
    company: str
    location: str
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    created: str | None = None
    description: str = ""
    url: str = ""


class EmployerCount(BaseModel):
    company: str
    postings: int


class SkillCount(BaseModel):
    skill: str
    postings: int


class DemandAnalysis(BaseModel):
    total_postings: int
    recent_postings_30d: int
    top_employers: list[EmployerCount]


class CompensationAnalysis(BaseModel):
    median_salary: float | None = None
    p25: float | None = None
    p75: float | None = None
    disclosing_share: float = 0.0
    currency: str = "USD"
    period: str = "year"


class SkillsAnalysis(BaseModel):
    top_skills: list[SkillCount]


class MarketAnalysis(BaseModel):
    demand: DemandAnalysis
    compensation: CompensationAnalysis
    skills: SkillsAnalysis


class Insight(BaseModel):
    finding: str
    confidence: ConfidenceTag
    postings_count: int


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    top_skills: list[str]


class MarketBrief(BaseModel):
    """The final structured brief (run notes are added separately in code)."""

    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    outlook_reason: str


# --- Used for batched skills extraction in the analyze node ---


class PostingSkills(BaseModel):
    id: str
    skills: list[str]


class BatchSkills(BaseModel):
    postings: list[PostingSkills]
