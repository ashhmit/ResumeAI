from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum

from dotenv import load_dotenv
try:
    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser
except ImportError:  # Deterministic analysis remains usable without optional LLM packages.
    ChatGroq = None
    ChatPromptTemplate = None
    JsonOutputParser = None
from pydantic import BaseModel, Field

load_dotenv()

# =============================================================================
# ENUMS AND CONSTANTS
# =============================================================================

class SkillCategory(str, Enum):
    PROGRAMMING_LANGUAGE = "programming_language"
    FRAMEWORK = "framework"
    DATABASE = "database"
    DEVELOPER_TOOL = "developer_tool"
    AI_ML = "ai_ml"
    CLOUD_PLATFORM = "cloud_platform"
    WEB_TECHNOLOGY = "web_technology"
    OPERATING_SYSTEM = "operating_system"
    SOFT_SKILL = "soft_skill"
    OTHER = "other"


class MatchStatus(str, Enum):
    MATCHING = "matching"
    PARTIAL = "partial"
    MISSING = "missing"


class ImportanceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SectionType(str, Enum):
    SUMMARY = "summary"
    SKILLS = "skills"
    EXPERIENCE = "experience"
    PROJECTS = "projects"
    EDUCATION = "education"
    CERTIFICATIONS = "certifications"
    ACHIEVEMENTS = "achievements"
    CONTACT = "contact"
    UNKNOWN = "unknown"


# =============================================================================
# PYDANTIC MODELS - RESUME PARSING
# =============================================================================

class ExtractedSkill(BaseModel):
    name: str = Field(description="Normalized skill name")
    category: SkillCategory = Field(description="Skill category")
    section: SectionType = Field(description="Resume section where found")
    supporting_text: str = Field(description="Original text context")
    confidence: float = Field(description="Confidence 0-1", ge=0.0, le=1.0)
    raw_mentions: List[str] = Field(default_factory=list, description="All raw mentions found")


class ContactInfo(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None
    portfolio: Optional[str] = None
    location: Optional[str] = None


class WorkExperience(BaseModel):
    title: str = ""
    company: str = ""
    location: str = ""
    start_date: str = ""
    end_date: str = ""
    description: str = ""
    bullet_points: List[str] = Field(default_factory=list)
    technologies: List[str] = Field(default_factory=list)


class Project(BaseModel):
    name: str = ""
    description: str = ""
    technologies: List[str] = Field(default_factory=list)
    role: str = ""
    duration: str = ""
    url: str = ""


class Education(BaseModel):
    degree: str = ""
    institution: str = ""
    location: str = ""
    graduation_date: str = ""
    gpa: str = ""
    honors: List[str] = Field(default_factory=list)


class Certification(BaseModel):
    name: str = ""
    issuer: str = ""
    date: str = ""
    url: str = ""


class ParsedResume(BaseModel):
    raw_text: str = ""
    contact: ContactInfo = Field(default_factory=ContactInfo)
    summary: str = ""
    skills: List[ExtractedSkill] = Field(default_factory=list)
    experience: List[WorkExperience] = Field(default_factory=list)
    projects: List[Project] = Field(default_factory=list)
    education: List[Education] = Field(default_factory=list)
    certifications: List[Certification] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    sections_found: List[SectionType] = Field(default_factory=list)


# =============================================================================
# PYDANTIC MODELS - JOB DESCRIPTION ANALYSIS
# =============================================================================

class JDRequirement(BaseModel):
    keyword: str
    category: SkillCategory
    importance: ImportanceLevel
    context: str = ""
    is_explicit: bool = True
    frequency: int = 1


class JobDescriptionAnalysis(BaseModel):
    raw_text: str = ""
    requirements: List[JDRequirement] = Field(default_factory=list)
    required_experience_years: Optional[int] = None
    required_education: List[str] = Field(default_factory=list)
    required_certifications: List[str] = Field(default_factory=list)
    soft_skills: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)


# =============================================================================
# PYDANTIC MODELS - SKILL GAP ANALYSIS
# =============================================================================

class SkillGapDetail(BaseModel):
    skill_name: str
    category: SkillCategory
    match_status: MatchStatus
    importance: ImportanceLevel
    jd_evidence: str
    resume_evidence: str
    explanation: str
    recommended_action: str
    confidence: float = Field(ge=0.0, le=1.0)


class SkillGapAnalysis(BaseModel):
    matching: List[SkillGapDetail] = Field(default_factory=list)
    partial: List[SkillGapDetail] = Field(default_factory=list)
    missing: List[SkillGapDetail] = Field(default_factory=list)
    match_percentage: float = 0.0
    high_priority_missing: List[SkillGapDetail] = Field(default_factory=list)


# =============================================================================
# PYDANTIC MODELS - KEYWORD OPTIMIZATION
# =============================================================================

class KeywordDetail(BaseModel):
    keyword: str
    category: SkillCategory
    importance: ImportanceLevel
    match_status: MatchStatus
    occurrence_count: int = 0
    jd_context: str = ""
    resume_evidence: str = ""
    recommendation: str = ""
    placement_suggestions: List[str] = Field(default_factory=list)


class KeywordOptimization(BaseModel):
    found: List[KeywordDetail] = Field(default_factory=list)
    missing: List[KeywordDetail] = Field(default_factory=list)
    related: List[KeywordDetail] = Field(default_factory=list)
    match_percentage: float = 0.0
    total_keywords: int = 0
    high_importance_missing: List[KeywordDetail] = Field(default_factory=list)


# =============================================================================
# PYDANTIC MODELS - IMPROVEMENT SUGGESTIONS
# =============================================================================

class ImprovementPriority(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ImprovementSuggestion(BaseModel):
    problem: str
    resume_evidence: str
    why_it_matters: str
    recommended_action: str
    priority: ImprovementPriority
    example_improvement: Optional[str] = None
    related_jd_requirements: List[str] = Field(default_factory=list)
    section: SectionType = SectionType.UNKNOWN


class ImprovementAnalysis(BaseModel):
    suggestions: List[ImprovementSuggestion] = Field(default_factory=list)
    high_priority_count: int = 0
    medium_priority_count: int = 0
    low_priority_count: int = 0


# =============================================================================
# PYDANTIC MODELS - ATS SCORING
# =============================================================================

class CategoryScoreDetail(BaseModel):
    category: str
    score: int = Field(ge=0, le=100)
    weight: float
    points_awarded: float
    max_points: float
    matched_count: int = 0
    total_count: int = 0
    reasons: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)


class ATSScore(BaseModel):
    overall_score: int = Field(ge=0, le=100)
    category_scores: List[CategoryScoreDetail] = Field(default_factory=list)
    matched_requirements: List[str] = Field(default_factory=list)
    partially_matched: List[str] = Field(default_factory=list)
    missing_requirements: List[str] = Field(default_factory=list)
    explanation: str = ""
    score_factors: List[str] = Field(default_factory=list)
    top_recommendations: List[str] = Field(default_factory=list)
    disclaimer: str = "This is an estimated Resume-Job Compatibility Score, not an actual employer ATS score."


# =============================================================================
# PYDANTIC MODELS - RESUME REWRITER
# =============================================================================

class RewriteItem(BaseModel):
    section: SectionType
    original: str
    improved: str
    explanation: str
    keywords_incorporated: List[str] = Field(default_factory=list)
    clarification_needed: bool = False
    clarification_question: Optional[str] = None


class ResumeRewrite(BaseModel):
    rewrites: List[RewriteItem] = Field(default_factory=list)


# =============================================================================
# PYDANTIC MODELS - COMPLETE ANALYSIS RESULT
# =============================================================================

class CompleteAnalysisResult(BaseModel):
    parsed_resume: ParsedResume
    jd_analysis: JobDescriptionAnalysis
    skill_gap: SkillGapAnalysis
    keyword_optimization: KeywordOptimization
    improvements: ImprovementAnalysis
    ats_score: ATSScore
    resume_rewrite: ResumeRewrite


# =============================================================================
# SKILL TAXONOMY AND SYNONYMS
# =============================================================================

SKILL_TAXONOMY: Dict[str, SkillCategory] = {
    # Programming Languages
    "python": SkillCategory.PROGRAMMING_LANGUAGE,
    "javascript": SkillCategory.PROGRAMMING_LANGUAGE,
    "typescript": SkillCategory.PROGRAMMING_LANGUAGE,
    "java": SkillCategory.PROGRAMMING_LANGUAGE,
    "c#": SkillCategory.PROGRAMMING_LANGUAGE,
    "c++": SkillCategory.PROGRAMMING_LANGUAGE,
    "go": SkillCategory.PROGRAMMING_LANGUAGE,
    "rust": SkillCategory.PROGRAMMING_LANGUAGE,
    "php": SkillCategory.PROGRAMMING_LANGUAGE,
    "ruby": SkillCategory.PROGRAMMING_LANGUAGE,
    "swift": SkillCategory.PROGRAMMING_LANGUAGE,
    "kotlin": SkillCategory.PROGRAMMING_LANGUAGE,
    "scala": SkillCategory.PROGRAMMING_LANGUAGE,
    "r": SkillCategory.PROGRAMMING_LANGUAGE,
    "matlab": SkillCategory.PROGRAMMING_LANGUAGE,
    "sql": SkillCategory.PROGRAMMING_LANGUAGE,
    "html": SkillCategory.WEB_TECHNOLOGY,
    "css": SkillCategory.WEB_TECHNOLOGY,
    "rest api": SkillCategory.WEB_TECHNOLOGY,
    "graphql": SkillCategory.WEB_TECHNOLOGY,
    "grpc": SkillCategory.WEB_TECHNOLOGY,

    # Frameworks
    "react": SkillCategory.FRAMEWORK,
    "vue": SkillCategory.FRAMEWORK,
    "angular": SkillCategory.FRAMEWORK,
    "svelte": SkillCategory.FRAMEWORK,
    "next.js": SkillCategory.FRAMEWORK,
    "nuxt": SkillCategory.FRAMEWORK,
    "django": SkillCategory.FRAMEWORK,
    "flask": SkillCategory.FRAMEWORK,
    "fastapi": SkillCategory.FRAMEWORK,
    "spring": SkillCategory.FRAMEWORK,
    "spring boot": SkillCategory.FRAMEWORK,
    "express": SkillCategory.FRAMEWORK,
    "node.js": SkillCategory.FRAMEWORK,
    "laravel": SkillCategory.FRAMEWORK,
    "rails": SkillCategory.FRAMEWORK,
    ".net": SkillCategory.FRAMEWORK,
    "hibernate": SkillCategory.FRAMEWORK,

    # Databases
    "postgresql": SkillCategory.DATABASE,
    "mysql": SkillCategory.DATABASE,
    "mongodb": SkillCategory.DATABASE,
    "redis": SkillCategory.DATABASE,
    "elasticsearch": SkillCategory.DATABASE,
    "sqlite": SkillCategory.DATABASE,
    "oracle": SkillCategory.DATABASE,
    "dynamodb": SkillCategory.DATABASE,
    "cassandra": SkillCategory.DATABASE,
    "snowflake": SkillCategory.DATABASE,
    "bigquery": SkillCategory.DATABASE,

    # Developer Tools
    "git": SkillCategory.DEVELOPER_TOOL,
    "github": SkillCategory.DEVELOPER_TOOL,
    "gitlab": SkillCategory.DEVELOPER_TOOL,
    "docker": SkillCategory.DEVELOPER_TOOL,
    "kubernetes": SkillCategory.DEVELOPER_TOOL,
    "jenkins": SkillCategory.DEVELOPER_TOOL,
    "github actions": SkillCategory.DEVELOPER_TOOL,
    "gitlab ci": SkillCategory.DEVELOPER_TOOL,
    "terraform": SkillCategory.DEVELOPER_TOOL,
    "ansible": SkillCategory.DEVELOPER_TOOL,
    "jira": SkillCategory.DEVELOPER_TOOL,
    "confluence": SkillCategory.DEVELOPER_TOOL,
    "vscode": SkillCategory.DEVELOPER_TOOL,
    "intellij": SkillCategory.DEVELOPER_TOOL,
    "postman": SkillCategory.DEVELOPER_TOOL,

    # AI/ML
    "machine learning": SkillCategory.AI_ML,
    "deep learning": SkillCategory.AI_ML,
    "nlp": SkillCategory.AI_ML,
    "computer vision": SkillCategory.AI_ML,
    "tensorflow": SkillCategory.AI_ML,
    "pytorch": SkillCategory.AI_ML,
    "keras": SkillCategory.AI_ML,
    "scikit-learn": SkillCategory.AI_ML,
    "hugging face": SkillCategory.AI_ML,
    "langchain": SkillCategory.AI_ML,
    "llm": SkillCategory.AI_ML,
    "prompt engineering": SkillCategory.AI_ML,
    "rag": SkillCategory.AI_ML,
    "vector database": SkillCategory.AI_ML,
    "pandas": SkillCategory.AI_ML,
    "numpy": SkillCategory.AI_ML,
    "matplotlib": SkillCategory.AI_ML,
    "seaborn": SkillCategory.AI_ML,

    # Cloud Platforms
    "aws": SkillCategory.CLOUD_PLATFORM,
    "azure": SkillCategory.CLOUD_PLATFORM,
    "gcp": SkillCategory.CLOUD_PLATFORM,
    "google cloud": SkillCategory.CLOUD_PLATFORM,
    "lambda": SkillCategory.CLOUD_PLATFORM,
    "ec2": SkillCategory.CLOUD_PLATFORM,
    "s3": SkillCategory.CLOUD_PLATFORM,
    "rds": SkillCategory.CLOUD_PLATFORM,
    "cloudformation": SkillCategory.CLOUD_PLATFORM,

    # Operating Systems
    "linux": SkillCategory.OPERATING_SYSTEM,
    "unix": SkillCategory.OPERATING_SYSTEM,
    "windows": SkillCategory.OPERATING_SYSTEM,
    "macos": SkillCategory.OPERATING_SYSTEM,
}

SKILL_SYNONYMS: Dict[str, List[str]] = {
    "javascript": ["javascript", "js", "ecmascript", "ecma script"],
    "typescript": ["typescript"],
    "python": ["python"],
    "r": ["r programming", "r language"],
    "java": ["java"],
    "c#": ["c#", "c sharp", "csharp"],
    "c++": ["c++", "cpp", "c plus plus"],
    "go": ["golang"],
    "rust": ["rust"],
    "php": ["php"],
    "ruby": ["ruby"],
    "swift": ["swift"],
    "kotlin": ["kotlin"],
    "scala": ["scala"],
    "react": ["react", "reactjs", "react.js"],
    "vue": ["vue", "vuejs", "vue.js"],
    "angular": ["angular", "angularjs", "angular.js"],
    "next.js": ["next.js", "nextjs", "next js"],
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "spring": ["spring", "spring boot", "springboot"],
    "express": ["express", "express.js", "expressjs"],
    "node.js": ["node.js", "nodejs"],
    "postgresql": ["postgresql", "postgres", "postgre sql"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "elasticsearch": ["elasticsearch", "elastic search"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud platform", "google cloud"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "git": ["git"],
    "github": ["github"],
    "gitlab": ["gitlab"],
    "jenkins": ["jenkins"],
    "terraform": ["terraform"],
    "ansible": ["ansible"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision"],
    "tensorflow": ["tensorflow", "tf"],
    "pytorch": ["pytorch"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "langchain": ["langchain", "lang chain"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "rest api": ["rest api", "rest apis", "restful api", "restful apis"],
    "graphql": ["graphql", "graph ql"],
    "grpc": ["grpc", "g-rpc"],
    "sql": ["sql", "structured query language"],
    "linux": ["linux"],
    "jira": ["jira"],
    "confluence": ["confluence"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
}

SOFT_SKILLS: Dict[str, List[str]] = {
    "communication": ["communication", "communicate", "verbal", "written", "presentation", "public speaking"],
    "leadership": ["leadership", "lead", "mentor", "coach", "manage", "supervise", "direct", "guide"],
    "teamwork": ["teamwork", "collaborate", "collaboration", "team player", "cross-functional"],
    "problem solving": ["problem solving", "problem-solving", "analytical", "critical thinking", "troubleshoot"],
    "adaptability": ["adaptability", "adaptable", "flexible", "agile", "quick learner"],
    "time management": ["time management", "prioritization", "organize", "deadline", "multitask"],
    "project management": ["project management", "project planning", "scrum master", "agile", "kanban"],
    "creativity": ["creativity", "creative", "innovation", "innovative", "design thinking"],
    "emotional intelligence": ["emotional intelligence", "empathy", "eq", "interpersonal"],
    "negotiation": ["negotiation", "negotiate", "influence", "persuade"],
    "decision making": ["decision making", "decision-making", "judgment", "decisive"],
    "conflict resolution": ["conflict resolution", "conflict management", "mediate"],
    "customer service": ["customer service", "client facing", "customer success", "support"],
    "attention to detail": ["attention to detail", "detail-oriented", "meticulous", "thorough"],
    "strategic thinking": ["strategic thinking", "strategic planning", "vision", "roadmap"],
}

SECTION_PATTERNS = {
    SectionType.SUMMARY: [r"\b(summary|profile|objective|about me|professional summary)\b"],
    SectionType.SKILLS: [r"\b(skills|technical skills|technologies|tech stack|competencies|expertise)\b"],
    SectionType.EXPERIENCE: [r"\b(experience|work experience|professional experience|employment|work history|career)\b"],
    SectionType.PROJECTS: [r"\b(projects|key projects|personal projects|side projects|portfolio)\b"],
    SectionType.EDUCATION: [r"\b(education|academic|degree|university|college|school)\b"],
    SectionType.CERTIFICATIONS: [r"\b(certifications|certificates|licenses|credentials)\b"],
    SectionType.ACHIEVEMENTS: [r"\b(achievements|accomplishments|awards|honors|recognitions)\b"],
}

ACTION_VERBS = [
    "achieved", "accomplished", "accelerated", "advanced", "architected", "automated",
    "boosted", "built", "created", "delivered", "designed", "developed", "directed",
    "engineered", "enhanced", "established", "executed", "expanded", "generated",
    "implemented", "improved", "increased", "initiated", "innovated", "launched",
    "led", "maximized", "optimized", "orchestrated", "pioneered", "produced",
    "reduced", "resolved", "revitalized", "scaled", "spearheaded", "streamlined",
    "strengthened", "transformed", "upgraded", "delivered", "exceeded", "surpassed",
]


def _extract_bullet_points(text: str) -> List[str]:
    """Extract bullet points from resume text."""
    bullets: List[str] = []
    lines = text.split("\n")
    for line in lines:
        stripped = line.strip()
        if re.match(r"^[\-\•\*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            content = re.sub(r"^[\-\•\*]\s+", "", stripped)
            content = re.sub(r"^\d+\.\s+", "", content)
            if len(content) > 20:
                bullets.append(content)
    return bullets


def _is_weak_bullet(bullet: str) -> bool:
    """Check if a bullet point is weak (passive, vague, no metrics)."""
    bullet_lower = bullet.lower()
    has_action_verb = any(bullet_lower.startswith(verb) for verb in ACTION_VERBS)
    has_metric = bool(re.search(r"\d+%|\$\d+|\d+\s*(users?|customers?|clients?|projects?|team|revenue|sales|performance)", bullet_lower))
    starts_with_passive = bullet_lower.startswith(("responsible for", "helped", "assisted", "worked on", "participated in", "involved in", "supported"))
    # Weak if: passive start OR no action verb OR no metric
    return starts_with_passive or not has_action_verb or not has_metric


def _suggest_action_verb(bullet: str) -> str:
    """Suggest a stronger action verb for a bullet point."""
    bullet_lower = bullet.lower()
    if any(kw in bullet_lower for kw in ["code", "develop", "program", "build", "create", "implement"]):
        return "Engineered"
    if any(kw in bullet_lower for kw in ["lead", "manage", "supervise", "direct", "oversee"]):
        return "Spearheaded"
    if any(kw in bullet_lower for kw in ["improve", "optimize", "enhance", "refactor", "upgrade"]):
        return "Optimized"
    if any(kw in bullet_lower for kw in ["analyze", "research", "investigate", "study"]):
        return "Analyzed"
    if any(kw in bullet_lower for kw in ["design", "architect", "plan", "structure"]):
        return "Architected"
    if any(kw in bullet_lower for kw in ["reduce", "decrease", "minimize", "cut"]):
        return "Reduced"
    if any(kw in bullet_lower for kw in ["increase", "grow", "expand", "scale", "boost"]):
        return "Accelerated"
    if any(kw in bullet_lower for kw in ["deliver", "ship", "release", "launch"]):
        return "Delivered"
    if any(kw in bullet_lower for kw in ["collaborate", "partner", "coordinate", "team"]):
        return "Collaborated"
    return "Achieved"


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _normalize_skill(skill: str) -> str:
    return skill.strip().lower()


def _expand_skill(skill: str) -> List[str]:
    key = _normalize_skill(skill)
    return SKILL_SYNONYMS.get(key, [key])


def _find_alias_matches(skill: str, text: str) -> List[re.Match]:
    """Find safe, token-bounded aliases for a canonical skill."""
    matches = []
    for alias in _expand_skill(skill):
        # Keep punctuation in technical names (C++, C#, .NET) while requiring
        # non-word boundaries around the complete alias.
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])"
        matches.extend(re.finditer(pattern, text, flags=re.IGNORECASE))
    return sorted(matches, key=lambda item: item.start())


def _get_skill_category(skill: str) -> SkillCategory:
    norm = _normalize_skill(skill)
    return SKILL_TAXONOMY.get(norm, SkillCategory.OTHER)


def _is_scanned_pdf(text: str) -> bool:
    """Detect if PDF appears to be scanned (very little extractable text)."""
    if not text or len(text.strip()) < 100:
        return True
    # Check for common scanned PDF artifacts
    words = text.split()
    if len(words) < 20:
        return True
    # Check if text is mostly non-alphanumeric
    alnum_ratio = sum(c.isalnum() for c in text) / len(text) if text else 0
    if alnum_ratio < 0.3:
        return True
    return False


# =============================================================================
# RESUME PARSING ENGINE
# =============================================================================

def parse_resume(resume_text: str) -> ParsedResume:
    """Extract structured information from resume text."""
    parsed = ParsedResume(raw_text=resume_text)

    # Extract contact info
    parsed.contact = _extract_contact_info(resume_text)

    # Identify sections
    sections = _identify_sections(resume_text)
    parsed.sections_found = list(sections.keys())

    # Extract each section
    if SectionType.SUMMARY in sections:
        parsed.summary = sections[SectionType.SUMMARY]

    if SectionType.SKILLS in sections:
        parsed.skills = _extract_skills(sections[SectionType.SKILLS], SectionType.SKILLS)

    if SectionType.EXPERIENCE in sections:
        parsed.experience = _extract_experience(sections[SectionType.EXPERIENCE])
        # Also extract skills from experience
        exp_skills = _extract_skills(sections[SectionType.EXPERIENCE], SectionType.EXPERIENCE)
        parsed.skills.extend(exp_skills)

    if SectionType.PROJECTS in sections:
        parsed.projects = _extract_projects(sections[SectionType.PROJECTS])
        # Also extract skills from projects
        proj_skills = _extract_skills(sections[SectionType.PROJECTS], SectionType.PROJECTS)
        parsed.skills.extend(proj_skills)

    if SectionType.EDUCATION in sections:
        parsed.education = _extract_education(sections[SectionType.EDUCATION])

    if SectionType.CERTIFICATIONS in sections:
        parsed.certifications = _extract_certifications(sections[SectionType.CERTIFICATIONS])

    if SectionType.ACHIEVEMENTS in sections:
        parsed.achievements = _extract_achievements(sections[SectionType.ACHIEVEMENTS])

    # Deduplicate skills
    parsed.skills = _deduplicate_skills(parsed.skills)

    return parsed


def _extract_contact_info(text: str) -> ContactInfo:
    contact = ContactInfo()

    # Email
    email_match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", text)
    if email_match:
        contact.email = email_match.group(0)

    # Phone
    phone_match = re.search(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", text)
    if phone_match:
        contact.phone = phone_match.group(0)

    # LinkedIn
    li_match = re.search(r"linkedin\.com/in/[\w-]+", text, re.IGNORECASE)
    if li_match:
        contact.linkedin = li_match.group(0)

    # GitHub
    gh_match = re.search(r"github\.com/[\w-]+", text, re.IGNORECASE)
    if gh_match:
        contact.github = gh_match.group(0)

    # Portfolio/Website
    portfolio_match = re.search(r"(https?://)?(www\.)?[\w-]+\.(com|io|dev|app|me|org)", text, re.IGNORECASE)
    if portfolio_match and not any(x in portfolio_match.group(0) for x in ["linkedin", "github", "gitlab"]):
        contact.portfolio = portfolio_match.group(0)

    # Name (first few lines, before email/phone)
    lines = text.split("\n")[:10]
    for line in lines:
        line = line.strip()
        if line and not any(x in line.lower() for x in ["@", "http", "phone", "email", "linkedin", "github"]):
            if len(line.split()) <= 4 and len(line) > 2:
                # Likely a name
                contact.name = line
                break

    return contact


def _identify_sections(text: str) -> Dict[SectionType, str]:
    """Split resume into sections based on headings."""
    sections: Dict[SectionType, str] = {}
    lines = text.split("\n")

    current_section = SectionType.UNKNOWN
    section_content: List[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Check if line is a section header
        found_section = None
        for section_type, patterns in SECTION_PATTERNS.items():
            if any(re.search(p, stripped, re.IGNORECASE) for p in patterns):
                # Check if it's a header (short line, possibly all caps or title case)
                if len(stripped) < 60 and (stripped.isupper() or stripped.istitle() or stripped.endswith(":")):
                    found_section = section_type
                    break

        if found_section:
            # Save previous section
            if current_section != SectionType.UNKNOWN and section_content:
                sections[current_section] = "\n".join(section_content)
            current_section = found_section
            section_content = []
        else:
            section_content.append(line)

    # Save last section
    if current_section != SectionType.UNKNOWN and section_content:
        sections[current_section] = "\n".join(section_content)

    return sections


def _extract_skills(text: str, section: SectionType) -> List[ExtractedSkill]:
    """Extract skills from text with categorization."""
    skills: List[ExtractedSkill] = []
    text_lower = text.lower()

    # Check for known skills
    for skill_name in SKILL_TAXONOMY:
        matches = _find_alias_matches(skill_name, text)
        if matches:
                # Get context around match
                contexts = []
                for m in matches[:3]:
                    start = max(0, m.start() - 50)
                    end = min(len(text), m.end() + 50)
                    contexts.append(text[start:end].strip())

                category = SKILL_TAXONOMY[skill_name]
                confidence = 0.9 if section == SectionType.SKILLS else 0.7

                skills.append(ExtractedSkill(
                    name=skill_name,
                    category=category,
                    section=section,
                    supporting_text="; ".join(contexts),
                    confidence=confidence,
                    raw_mentions=list(dict.fromkeys(m.group(0) for m in matches[:5]))
                ))

    # Also detect soft skills
    for soft_skill, synonyms in SOFT_SKILLS.items():
        for syn in synonyms:
            if re.search(r"\b" + re.escape(syn) + r"\b", text_lower):
                skills.append(ExtractedSkill(
                    name=soft_skill,
                    category=SkillCategory.SOFT_SKILL,
                    section=section,
                    supporting_text=f"Found '{syn}' in {section.value}",
                    confidence=0.7,
                    raw_mentions=[syn]
                ))
                break

    return skills


def _extract_experience(text: str) -> List[WorkExperience]:
    experiences: List[WorkExperience] = []

    # Split by potential job entries (look for date patterns, company names)
    lines = text.split("\n")
    current_exp: Optional[WorkExperience] = None
    bullet_buffer: List[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Check for job title/company pattern
        # Pattern: Title at Company | Date
        title_company_match = re.search(
            r"^(.+?)\s+(?:at|@|,)\s+(.+?)\s*[\|\-–]\s*(.+)$",
            stripped, re.IGNORECASE
        )
        # Pattern: Title, Company, Date
        if not title_company_match:
            title_company_match = re.search(
                r"^(.+?),\s*(.+?),\s*(.+)$",
                stripped
            )

        # Date pattern alone might indicate new entry
        date_match = re.search(
            r"\b(20\d{2}|19\d{2})\s*[\-–to]+\s*(20\d{2}|19\d{2}|present|current)",
            stripped, re.IGNORECASE
        )

        is_new_entry = bool(title_company_match or date_match)

        if is_new_entry and current_exp:
            current_exp.bullet_points = bullet_buffer
            # Extract technologies from bullets
            current_exp.technologies = _extract_tech_from_bullets(bullet_buffer)
            experiences.append(current_exp)
            bullet_buffer = []
            current_exp = WorkExperience()

        if not current_exp:
            current_exp = WorkExperience()

        if title_company_match:
            current_exp.title = title_company_match.group(1).strip()
            current_exp.company = title_company_match.group(2).strip()
            current_exp.start_date = title_company_match.group(3).strip()
        elif date_match:
            current_exp.start_date = date_match.group(0)
        else:
            # Could be description or bullet
            if re.match(r"^[\-\•\*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
                bullet = re.sub(r"^[\-\•\*]\s+", "", stripped)
                bullet = re.sub(r"^\d+\.\s+", "", bullet)
                bullet_buffer.append(bullet)
            elif not current_exp.description:
                current_exp.description = stripped
            else:
                current_exp.description += " " + stripped

    # Don't forget last entry
    if current_exp:
        current_exp.bullet_points = bullet_buffer
        current_exp.technologies = _extract_tech_from_bullets(bullet_buffer)
        experiences.append(current_exp)

    return experiences


def _extract_tech_from_bullets(bullets: List[str]) -> List[str]:
    techs: Set[str] = set()
    text = " ".join(bullets).lower()
    for skill in SKILL_TAXONOMY:
        if re.search(r"\b" + re.escape(skill) + r"\b", text):
            techs.add(skill)
    return list(techs)


def _extract_projects(text: str) -> List[Project]:
    projects: List[Project] = []
    lines = text.split("\n")
    current_proj: Optional[Project] = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Check for project header (often bold, or with | separator)
        if re.match(r"^[\-\•\*]\s+\*\*.+\*\*", stripped) or \
           re.match(r"^\*\*.+\*\*", stripped) or \
           (len(stripped) < 80 and any(kw in stripped.lower() for kw in ["project", "app", "system", "platform", "tool"])):
            if current_proj:
                projects.append(current_proj)
            current_proj = Project()
            current_proj.name = stripped.strip("*•- ").strip()
        elif current_proj:
            if re.match(r"^[\-\•\*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
                bullet = re.sub(r"^[\-\•\*]\s+", "", stripped)
                bullet = re.sub(r"^\d+\.\s+", "", bullet)
                current_proj.description += bullet + " "
                current_proj.technologies.extend(_extract_tech_from_bullets([bullet]))
            else:
                current_proj.description += stripped + " "

    if current_proj:
        projects.append(current_proj)

    return projects


def _extract_education(text: str) -> List[Education]:
    education: List[Education] = []
    lines = text.split("\n")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Look for degree patterns
        degree_match = re.search(
            r"(bachelor|master|phd|doctorate|b\.?s\.?|m\.?s\.?|b\.?a\.?|m\.?a\.?|mba|associate|diploma)",
            stripped, re.IGNORECASE
        )
        if degree_match:
            edu = Education()
            edu.degree = stripped
            # Try to extract institution
            inst_match = re.search(r"(?:at|from|,)\s+(.+?)(?:\s*\d{4}|$)", stripped, re.IGNORECASE)
            if inst_match:
                edu.institution = inst_match.group(1).strip()
            # Extract year
            year_match = re.search(r"\b(20\d{2}|19\d{2})\b", stripped)
            if year_match:
                edu.graduation_date = year_match.group(1)
            education.append(edu)

    return education


def _extract_certifications(text: str) -> List[Certification]:
    certs: List[Certification] = []
    lines = text.split("\n")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^[\-\•\*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            cert_name = re.sub(r"^[\-\•\*]\s+", "", stripped)
            cert_name = re.sub(r"^\d+\.\s+", "", cert_name)
            cert = Certification(name=cert_name)
            certs.append(cert)

    return certs


def _extract_achievements(text: str) -> List[str]:
    achievements: List[str] = []
    lines = text.split("\n")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^[\-\•\*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            ach = re.sub(r"^[\-\•\*]\s+", "", stripped)
            ach = re.sub(r"^\d+\.\s+", "", ach)
            achievements.append(ach)

    return achievements


def _deduplicate_skills(skills: List[ExtractedSkill]) -> List[ExtractedSkill]:
    seen: Dict[str, ExtractedSkill] = {}
    for skill in skills:
        key = skill.name.lower()
        if key not in seen or skill.confidence > seen[key].confidence:
            seen[key] = skill
        else:
            # Merge supporting text
            seen[key].supporting_text += "; " + skill.supporting_text
            seen[key].raw_mentions.extend(skill.raw_mentions)
    return list(seen.values())


# =============================================================================
# JOB DESCRIPTION ANALYSIS
# =============================================================================

def analyze_job_description(jd_text: str) -> JobDescriptionAnalysis:
    """Extract structured requirements from job description."""
    jd = JobDescriptionAnalysis(raw_text=jd_text)
    jd_lower = jd_text.lower()

    # Extract required experience years
    exp_match = re.search(r"(\d+)\+?\s*years?", jd_lower)
    if exp_match:
        jd.required_experience_years = int(exp_match.group(1))

    # Extract requirements by category
    for skill_name in SKILL_TAXONOMY:
        matches = _find_alias_matches(skill_name, jd_text)
        if matches:
            # Determine importance from the closest occurrence, not the first
            # occurrence in the entire description.
            importance = max(
                (_determine_importance(jd_text, match.start()) for match in matches),
                key=lambda level: {ImportanceLevel.LOW: 0, ImportanceLevel.MEDIUM: 1, ImportanceLevel.HIGH: 2}[level]
            )
            first = matches[0]
            start = max(0, first.start() - 100)
            end = min(len(jd_text), first.end() + 100)
            context = jd_text[start:end].strip()
            jd.requirements.append(JDRequirement(
                keyword=skill_name,
                category=SKILL_TAXONOMY[skill_name],
                importance=importance,
                context=context,
                is_explicit=True,
                frequency=len(matches)
            ))

    # Extract soft skills
    for soft_skill, synonyms in SOFT_SKILLS.items():
        for syn in synonyms:
            if re.search(r"\b" + re.escape(syn) + r"\b", jd_lower):
                jd.soft_skills.append(soft_skill)
                break

    # Extract education requirements
    edu_keywords = ["bachelor", "master", "phd", "degree", "diploma", "b.s.", "m.s.", "mba"]
    for edu in edu_keywords:
        if edu in jd_lower:
            jd.required_education.append(edu)

    # Extract certification requirements
    cert_keywords = ["certified", "certification", "certificate", "license"]
    for cert in cert_keywords:
        if cert in jd_lower:
            # Find the full phrase
            pattern = r"[^.]*" + re.escape(cert) + r"[^.]*\."
            matches = re.findall(pattern, jd_text, re.IGNORECASE)
            jd.required_certifications.extend([m.strip() for m in matches])

    # Extract responsibilities
    resp_patterns = [
        r"(?:responsible for|duties include|will be responsible for|key responsibilities)[:\s](.+?)(?:\n\n|\n[A-Z]|$)",
        r"[\-\•\*]\s*(.+)"
    ]
    for pattern in resp_patterns:
        matches = re.findall(pattern, jd_text, re.IGNORECASE | re.DOTALL)
        for m in matches:
            if len(m.strip()) > 20:
                jd.responsibilities.append(m.strip()[:200])

    # Deduplicate requirements
    jd.requirements = _deduplicate_jd_requirements(jd.requirements)

    return jd


def _determine_importance(text: str, position: int) -> ImportanceLevel:
    """Determine importance based on surrounding context."""
    # Look at surrounding words
    start = max(0, position - 50)
    end = min(len(text), position + 50)
    context = text[start:end].lower()

    high_indicators = ["required", "must have", "essential", "mandatory", "critical", "expert", "proficient"]
    low_indicators = ["nice to have", "preferred", "bonus", "plus", "familiarity", "awareness", "optional"]

    for ind in high_indicators:
        if ind in context:
            return ImportanceLevel.HIGH
    for ind in low_indicators:
        if ind in context:
            return ImportanceLevel.LOW
    return ImportanceLevel.MEDIUM


def _deduplicate_jd_requirements(reqs: List[JDRequirement]) -> List[JDRequirement]:
    seen: Dict[str, JDRequirement] = {}
    for req in reqs:
        if req.keyword not in seen:
            seen[req.keyword] = req
        else:
            # Keep highest importance
            if req.importance == ImportanceLevel.HIGH:
                seen[req.keyword] = req
            elif req.importance == ImportanceLevel.MEDIUM and seen[req.keyword].importance == ImportanceLevel.LOW:
                seen[req.keyword] = req
            # Merge frequency
            seen[req.keyword].frequency += req.frequency
    return list(seen.values())


# =============================================================================
# SKILL GAP ANALYSIS
# =============================================================================

def analyze_skill_gap(parsed_resume: ParsedResume, jd_analysis: JobDescriptionAnalysis) -> SkillGapAnalysis:
    """Advanced skill gap analysis with evidence and explanations."""
    gap = SkillGapAnalysis()

    # Build resume skill lookup
    resume_skills: Dict[str, ExtractedSkill] = {s.name.lower(): s for s in parsed_resume.skills}

    for req in jd_analysis.requirements:
        skill_lower = req.keyword.lower()
        category = req.category
        importance = req.importance
        jd_evidence = req.context

        if skill_lower in resume_skills:
            resume_skill = resume_skills[skill_lower]
            # Check if evidence is strong enough
            if resume_skill.confidence >= 0.7:
                gap.matching.append(SkillGapDetail(
                    skill_name=req.keyword,
                    category=category,
                    match_status=MatchStatus.MATCHING,
                    importance=importance,
                    jd_evidence=jd_evidence,
                    resume_evidence=resume_skill.supporting_text,
                    explanation=f"Direct match found in {resume_skill.section.value} section.",
                    recommended_action="Highlight this skill prominently in your skills section.",
                    confidence=resume_skill.confidence
                ))
            else:
                gap.partial.append(SkillGapDetail(
                    skill_name=req.keyword,
                    category=category,
                    match_status=MatchStatus.PARTIAL,
                    importance=importance,
                    jd_evidence=jd_evidence,
                    resume_evidence=resume_skill.supporting_text,
                    explanation=f"Skill mentioned but evidence is weak (confidence: {resume_skill.confidence:.0%}).",
                    recommended_action="Add more specific examples or projects demonstrating this skill.",
                    confidence=resume_skill.confidence
                ))
        else:
            # Check for related skills (partial match)
            partial_match = _find_partial_match(req.keyword, resume_skills)
            if partial_match:
                gap.partial.append(SkillGapDetail(
                    skill_name=req.keyword,
                    category=category,
                    match_status=MatchStatus.PARTIAL,
                    importance=importance,
                    jd_evidence=jd_evidence,
                    resume_evidence=partial_match.supporting_text,
                    explanation=f"Related skill '{partial_match.name}' found, but not direct '{req.keyword}' experience.",
                    recommended_action=f"Clarify your {req.keyword} experience or add relevant projects.",
                    confidence=0.5
                ))
            else:
                detail = SkillGapDetail(
                    skill_name=req.keyword,
                    category=category,
                    match_status=MatchStatus.MISSING,
                    importance=importance,
                    jd_evidence=jd_evidence,
                    resume_evidence="No evidence found in resume.",
                    explanation=f"Job requires '{req.keyword}' but no matching evidence found in resume.",
                    recommended_action=f"Consider learning {req.keyword} or highlighting related experience.",
                    confidence=0.9
                )
                gap.missing.append(detail)
                if importance == ImportanceLevel.HIGH:
                    gap.high_priority_missing.append(detail)

    # Calculate match percentage
    # Importance-weighted coverage: HIGH requirements matter more than optional ones.
    all_details = gap.matching + gap.partial + gap.missing
    if all_details:
        importance_weight = {ImportanceLevel.HIGH: 3.0, ImportanceLevel.MEDIUM: 2.0, ImportanceLevel.LOW: 1.0}
        earned = sum(importance_weight[item.importance] * (1.0 if item.match_status == MatchStatus.MATCHING else 0.5 if item.match_status == MatchStatus.PARTIAL else 0.0) for item in all_details)
        possible = sum(importance_weight[item.importance] for item in all_details)
        gap.match_percentage = round((earned / possible) * 100, 1) if possible else 0.0

    return gap


def _find_partial_match(skill: str, resume_skills: Dict[str, ExtractedSkill]) -> Optional[ExtractedSkill]:
    """Find related but not identical skill."""
    skill_lower = skill.lower()
    # Related technologies are not interchangeable. These groups only signal
    # adjacent experience and always remain PARTIAL, never a direct match.
    related_groups = [
        {"postgresql", "mysql", "sqlite", "mongodb"},
        {"aws", "azure", "gcp"},
        {"react", "vue", "angular"},
        {"django", "flask", "fastapi"},
        {"tensorflow", "pytorch"},
        {"git", "github", "gitlab"},
    ]
    for group in related_groups:
        if skill_lower in group:
            for related in group:
                if related in resume_skills and related != skill_lower:
                    return resume_skills[related]
    return None


# =============================================================================
# KEYWORD OPTIMIZATION
# =============================================================================

def analyze_keywords(parsed_resume: ParsedResume, jd_analysis: JobDescriptionAnalysis) -> KeywordOptimization:
    """Intelligent keyword extraction and comparison."""
    opt = KeywordOptimization()
    resume_text = parsed_resume.raw_text.lower()

    # Process each JD requirement as a keyword
    for req in jd_analysis.requirements:
        keyword = req.keyword
        jd_count = req.frequency

        # Count the canonical term and safe aliases with token boundaries.
        matches = _find_alias_matches(keyword, parsed_resume.raw_text)
        resume_count = len(matches)

        if resume_count > 0:
            evidence = _find_keyword_evidence(matches[0].group(0), parsed_resume.raw_text)
            opt.found.append(KeywordDetail(
                keyword=keyword,
                category=req.category,
                importance=req.importance,
                match_status=MatchStatus.MATCHING,
                occurrence_count=resume_count,
                jd_context=req.context,
                resume_evidence=evidence,
                recommendation="Keyword present. Ensure it appears in skills section and relevant experience bullets."
            ))
        else:
            # Check for variations
            synonyms = _expand_skill(keyword)
            found_variation = None
            for syn in synonyms:
                if re.search(r"\b" + re.escape(syn) + r"\b", resume_text):
                    found_variation = syn
                    break

            if found_variation:
                opt.related.append(KeywordDetail(
                    keyword=keyword,
                    category=req.category,
                    importance=req.importance,
                    match_status=MatchStatus.PARTIAL,
                    occurrence_count=0,
                    jd_context=req.context,
                    resume_evidence=f"Found variation: '{found_variation}'",
                    recommendation=f"Consider using the standard term '{keyword}' instead of '{found_variation}' for ATS matching."
                ))
            else:
                placement = _suggest_placement(keyword, req.category, parsed_resume)
                detail = KeywordDetail(
                    keyword=keyword,
                    category=req.category,
                    importance=req.importance,
                    match_status=MatchStatus.MISSING,
                    occurrence_count=0,
                    jd_context=req.context,
                    resume_evidence="Not found in resume.",
                    recommendation=f"Add '{keyword}' if you have genuine experience with it.",
                    placement_suggestions=placement
                )
                opt.missing.append(detail)
                if req.importance == ImportanceLevel.HIGH:
                    opt.high_importance_missing.append(detail)

    # Include soft-skill terms once, with explicit evidence when present.
    requirement_names = {req.keyword.lower() for req in jd_analysis.requirements}
    for soft in jd_analysis.soft_skills:
        if soft.lower() in requirement_names:
            continue
        aliases = SOFT_SKILLS.get(soft, [soft])
        found_alias = next((alias for alias in aliases if re.search(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", parsed_resume.raw_text, re.IGNORECASE)), None)
        if found_alias:
            opt.found.append(KeywordDetail(
                keyword=soft, category=SkillCategory.SOFT_SKILL,
                importance=ImportanceLevel.MEDIUM, match_status=MatchStatus.MATCHING,
                occurrence_count=len(re.findall(rf"(?<![A-Za-z0-9_]){re.escape(found_alias)}(?![A-Za-z0-9_])", parsed_resume.raw_text, re.IGNORECASE)),
                jd_context=f"Job description mentions {soft}.",
                resume_evidence=_find_keyword_evidence(found_alias, parsed_resume.raw_text),
                recommendation="Present in the resume. Keep it supported by a concrete example where possible."
            ))
        else:
            opt.missing.append(KeywordDetail(
                keyword=soft, category=SkillCategory.SOFT_SKILL,
                importance=ImportanceLevel.MEDIUM, match_status=MatchStatus.MISSING,
                occurrence_count=0, jd_context=f"Job description mentions {soft}.",
                resume_evidence="No supporting phrase found in resume.",
                recommendation=f"Mention '{soft}' only if you can support it with a genuine example."
            ))

    all_keywords = opt.found + opt.related + opt.missing
    opt.total_keywords = len(all_keywords)
    if all_keywords:
        importance_weight = {ImportanceLevel.HIGH: 3.0, ImportanceLevel.MEDIUM: 2.0, ImportanceLevel.LOW: 1.0}
        earned = sum(importance_weight[item.importance] * (1.0 if item.match_status == MatchStatus.MATCHING else 0.5 if item.match_status == MatchStatus.PARTIAL else 0.0) for item in all_keywords)
        possible = sum(importance_weight[item.importance] for item in all_keywords)
        opt.match_percentage = round((earned / possible) * 100, 1) if possible else 0.0

    return opt


def _find_keyword_evidence(keyword: str, resume_text: str) -> str:
    """Find context where keyword appears in resume."""
    pattern = r".{0,100}\b" + re.escape(keyword) + r"\b.{0,100}"
    matches = re.findall(pattern, resume_text, re.IGNORECASE)
    if matches:
        return matches[0].strip()
    return ""


def _suggest_placement(keyword: str, category: SkillCategory, parsed: ParsedResume) -> List[str]:
    """Suggest natural placement for missing keyword."""
    suggestions = []
    if category in [SkillCategory.PROGRAMMING_LANGUAGE, SkillCategory.FRAMEWORK, SkillCategory.DATABASE]:
        suggestions.append("Add to Technical Skills section")
        if parsed.projects:
            suggestions.append("Mention in relevant project descriptions")
        if parsed.experience:
            suggestions.append("Include in work experience bullet points")
    elif category == SkillCategory.SOFT_SKILL:
        suggestions.append("Include in Professional Summary")
        suggestions.append("Demonstrate in experience bullet points with examples")
    else:
        suggestions.append("Add to Skills section under appropriate category")
    return suggestions


# =============================================================================
# IMPROVEMENT SUGGESTIONS
# =============================================================================

def analyze_improvements(parsed_resume: ParsedResume, jd_analysis: JobDescriptionAnalysis,
                          skill_gap: SkillGapAnalysis, keyword_opt: KeywordOptimization) -> ImprovementAnalysis:
    """Generate evidence-based improvement suggestions."""
    suggestions: List[ImprovementSuggestion] = []

    # 1. Weak professional summary
    if not parsed_resume.summary or len(parsed_resume.summary) < 50:
        suggestions.append(ImprovementSuggestion(
            problem="Professional summary is missing or too brief.",
            resume_evidence=f"Summary length: {len(parsed_resume.summary)} characters",
            why_it_matters="A strong summary immediately communicates your value proposition and key qualifications.",
            recommended_action="Write a 3-5 sentence summary highlighting your years of experience, key skills, and target role.",
            priority=ImprovementPriority.HIGH,
            example_improvement=None,
            section=SectionType.SUMMARY
        ))

    # 2. Missing high-priority skills
    for missing in skill_gap.high_priority_missing[:3]:
        suggestions.append(ImprovementSuggestion(
            problem=f"Missing high-importance skill: {missing.skill_name}",
            resume_evidence=missing.resume_evidence,
            why_it_matters=f"This skill is explicitly required in the job description and is critical for the role.",
            recommended_action=f"Add {missing.skill_name} to your skills section if you have experience, or create a learning plan to acquire it.",
            priority=ImprovementPriority.HIGH,
            related_jd_requirements=[missing.skill_name],
            section=SectionType.SKILLS
        ))

    # 3. Weak bullet points
    weak_bullets = []
    for exp in parsed_resume.experience:
        for bullet in exp.bullet_points:
            if _is_weak_bullet(bullet):
                weak_bullets.append((bullet, exp.title, exp.company))

    if weak_bullets:
        suggestions.append(ImprovementSuggestion(
            problem=f"{len(weak_bullets)} bullet points use passive language or lack measurable results.",
            resume_evidence=f"Examples: {'; '.join([b[0][:60] for b in weak_bullets[:3]])}",
            why_it_matters="Strong action verbs and quantified achievements demonstrate impact and catch recruiter attention.",
            recommended_action="Rewrite each bullet with a clear action, the work performed, and the outcome. Add numbers only when you can verify them; do not invent metrics.",
            priority=ImprovementPriority.HIGH,
            example_improvement=None,
            section=SectionType.EXPERIENCE
        ))

    # 4. Missing keywords
    high_missing = [k for k in keyword_opt.missing if k.importance == ImportanceLevel.HIGH]
    if high_missing:
        suggestions.append(ImprovementSuggestion(
            problem=f"{len(high_missing)} high-importance keywords from job description are missing.",
            resume_evidence=f"Missing: {', '.join([k.keyword for k in high_missing[:5]])}",
            why_it_matters="ATS systems and recruiters search for these specific terms. Missing them reduces visibility.",
            recommended_action="Naturally incorporate missing keywords into skills, summary, and experience sections where you have genuine experience.",
            priority=ImprovementPriority.HIGH,
            related_jd_requirements=[k.keyword for k in high_missing],
            section=SectionType.SKILLS
        ))

    # 5. Missing sections
    missing_sections = []
    if SectionType.PROJECTS not in parsed_resume.sections_found:
        missing_sections.append("Projects")
    if SectionType.CERTIFICATIONS not in parsed_resume.sections_found:
        missing_sections.append("Certifications")
    if missing_sections:
        suggestions.append(ImprovementSuggestion(
            problem=f"Missing standard resume sections: {', '.join(missing_sections)}",
            resume_evidence=f"Sections found: {[s.value for s in parsed_resume.sections_found]}",
            why_it_matters="Complete resume structure helps ATS parsing and shows professionalism.",
            recommended_action=f"Add {', '.join(missing_sections)} section(s) with relevant content.",
            priority=ImprovementPriority.MEDIUM,
            section=SectionType.PROJECTS
        ))

    # 6. Contact info incomplete
    contact_issues = []
    if not parsed_resume.contact.linkedin:
        contact_issues.append("LinkedIn")
    if not parsed_resume.contact.github:
        contact_issues.append("GitHub")
    if contact_issues:
        suggestions.append(ImprovementSuggestion(
            problem=f"Missing professional links: {', '.join(contact_issues)}",
            resume_evidence="Contact info extracted from resume",
            why_it_matters="LinkedIn and GitHub profiles provide additional credibility and showcase your work.",
            recommended_action="Add LinkedIn and GitHub URLs to your contact information.",
            priority=ImprovementPriority.MEDIUM,
            section=SectionType.CONTACT
        ))

    # 7. Education details
    if parsed_resume.education:
        for edu in parsed_resume.education:
            if not edu.graduation_date:
                suggestions.append(ImprovementSuggestion(
                    problem="Education entry missing graduation date.",
                    resume_evidence=f"Degree: {edu.degree}",
                    why_it_matters="Graduation dates help employers understand your career timeline.",
                    recommended_action="Add graduation year to education entries.",
                    priority=ImprovementPriority.LOW,
                    section=SectionType.EDUCATION
                ))
                break

    # Count priorities
    analysis = ImprovementAnalysis(suggestions=suggestions)
    analysis.high_priority_count = sum(1 for s in suggestions if s.priority == ImprovementPriority.HIGH)
    analysis.medium_priority_count = sum(1 for s in suggestions if s.priority == ImprovementPriority.MEDIUM)
    analysis.low_priority_count = sum(1 for s in suggestions if s.priority == ImprovementPriority.LOW)

    return analysis


# =============================================================================
# ATS COMPATIBILITY SCORING
# =============================================================================

def calculate_ats_score(parsed_resume: ParsedResume, jd_analysis: JobDescriptionAnalysis,
                         skill_gap: SkillGapAnalysis, keyword_opt: KeywordOptimization) -> ATSScore:
    """Calculate deterministic ATS compatibility score with new weight distribution."""
    # Weights: Technical Skills 30%, Keywords 20%, Experience 20%, Projects 15%, Education 5%, Formatting 10%

    category_scores: List[CategoryScoreDetail] = []
    matched_reqs: List[str] = []
    partial_reqs: List[str] = []
    missing_reqs: List[str] = []
    score_factors: List[str] = []

    # 1. Technical Skills (30%)
    total_jd_skills = len([r for r in jd_analysis.requirements if r.category != SkillCategory.SOFT_SKILL])
    matched_skills = len([s for s in skill_gap.matching if s.category != SkillCategory.SOFT_SKILL])
    partial_skills = len([s for s in skill_gap.partial if s.category != SkillCategory.SOFT_SKILL])
    missing_skills = len([s for s in skill_gap.missing if s.category != SkillCategory.SOFT_SKILL])

    if total_jd_skills > 0:
        skill_score = int(round(skill_gap.match_percentage))
    else:
        skill_score = 100  # No technical skill requirements were stated.

    skill_points = skill_score * 0.30
    category_scores.append(CategoryScoreDetail(
        category="Technical Skills Match",
        score=skill_score,
        weight=0.30,
        points_awarded=skill_points,
        max_points=30.0,
        matched_count=matched_skills,
        total_count=total_jd_skills,
        reasons=[f"Matched {matched_skills} of {total_jd_skills} required technical skills"],
        evidence=[f"Matching: {', '.join([s.skill_name for s in skill_gap.matching[:5]])}"]
    ))

    for s in skill_gap.matching:
        if s.category != SkillCategory.SOFT_SKILL:
            matched_reqs.append(s.skill_name)
    for s in skill_gap.partial:
        if s.category != SkillCategory.SOFT_SKILL:
            partial_reqs.append(s.skill_name)
    for s in skill_gap.missing:
        if s.category != SkillCategory.SOFT_SKILL:
            missing_reqs.append(s.skill_name)

    # 2. Keywords (20%)
    keyword_score = int(keyword_opt.match_percentage)
    keyword_points = keyword_score * 0.20
    category_scores.append(CategoryScoreDetail(
        category="Job Description Keywords",
        score=keyword_score,
        weight=0.20,
        points_awarded=keyword_points,
        max_points=20.0,
        matched_count=len(keyword_opt.found),
        total_count=keyword_opt.total_keywords,
        reasons=[f"Found {len(keyword_opt.found)} of {keyword_opt.total_keywords} keywords"],
        evidence=[f"Missing high-importance: {', '.join([k.keyword for k in keyword_opt.high_importance_missing[:5]])}"]
    ))

    # 3. Experience Relevance (20%)
    exp_score, exp_reasons, exp_evidence = _score_experience_relevance(parsed_resume, jd_analysis)
    exp_points = exp_score * 0.20
    category_scores.append(CategoryScoreDetail(
        category="Experience Relevance",
        score=exp_score,
        weight=0.20,
        points_awarded=exp_points,
        max_points=20.0,
        reasons=exp_reasons,
        evidence=exp_evidence
    ))

    # 4. Project Relevance (15%)
    proj_score, proj_reasons, proj_evidence = _score_project_relevance(parsed_resume, jd_analysis)
    proj_points = proj_score * 0.15
    category_scores.append(CategoryScoreDetail(
        category="Project Relevance",
        score=proj_score,
        weight=0.15,
        points_awarded=proj_points,
        max_points=15.0,
        reasons=proj_reasons,
        evidence=proj_evidence
    ))

    # 5. Education (5%)
    edu_score, edu_reasons, edu_evidence = _score_education_relevance(parsed_resume, jd_analysis)
    edu_points = edu_score * 0.05
    category_scores.append(CategoryScoreDetail(
        category="Education Match",
        score=edu_score,
        weight=0.05,
        points_awarded=edu_points,
        max_points=5.0,
        reasons=edu_reasons,
        evidence=edu_evidence
    ))

    # 6. Formatting (10%)
    fmt_score, fmt_reasons, fmt_evidence = _score_formatting_quality(parsed_resume)
    fmt_points = fmt_score * 0.10
    category_scores.append(CategoryScoreDetail(
        category="Resume Formatting",
        score=fmt_score,
        weight=0.10,
        points_awarded=fmt_points,
        max_points=10.0,
        reasons=fmt_reasons,
        evidence=fmt_evidence
    ))

    # Overall score
    overall = int(sum(c.points_awarded for c in category_scores))

    # Collect score factors
    for cat in category_scores:
        if cat.score < 70:
            score_factors.append(f"{cat.category}: {cat.score}/100 (weight: {int(cat.weight*100)}%)")

    # Top recommendations
    top_recs = []
    if missing_skills > 0:
        top_recs.append(f"Add {missing_skills} missing technical skills to your resume")
    if keyword_opt.high_importance_missing:
        top_recs.append(f"Incorporate {len(keyword_opt.high_importance_missing)} high-priority missing keywords")
    if exp_score < 60:
        top_recs.append("Strengthen experience section with more relevant details and metrics")
    if proj_score < 50:
        top_recs.append("Add relevant projects demonstrating required technologies")
    if fmt_score < 70:
        top_recs.append("Improve resume formatting and structure")

    explanation = (
        f"Estimated Resume-Job Compatibility Score: {overall}/100. "
        f"This score reflects how well your resume matches the job requirements across "
        f"technical skills, keywords, experience, projects, education, and formatting. "
        f"It is an AI-generated estimate, not an actual employer ATS score."
    )

    return ATSScore(
        overall_score=overall,
        category_scores=category_scores,
        matched_requirements=matched_reqs,
        partially_matched=partial_reqs,
        missing_requirements=missing_reqs,
        explanation=explanation,
        score_factors=score_factors,
        top_recommendations=top_recs
    )


def _score_experience_relevance(parsed: ParsedResume, jd: JobDescriptionAnalysis) -> Tuple[int, List[str], List[str]]:
    reasons = []
    evidence = []
    score = 0

    # Years of experience
    resume_years = _extract_total_years(parsed.raw_text)
    required_years = jd.required_experience_years or 0

    if required_years > 0:
        if resume_years >= required_years:
            score += 50
            reasons.append(f"Experience ({resume_years}+ years) meets requirement ({required_years}+ years)")
        else:
            score += int(25 * resume_years / required_years)
            reasons.append(f"Experience ({resume_years} years) below requirement ({required_years} years)")
    elif resume_years > 0:
        score += 65
        reasons.append(f"Experience history detected ({resume_years} years); no minimum years specified in the job description")
    else:
        # No explicit experience requirement: keep this component neutral for
        # students/freshers instead of assigning an automatic zero.
        score += 60
        reasons.append("No minimum professional experience specified; neutral baseline applied")

    evidence.append(f"Detected experience: {resume_years} years")

    # Role relevance
    jd_roles = [r for r in jd.responsibilities if any(kw in r.lower() for kw in ["engineer", "developer", "manager", "lead", "architect"])]
    if parsed.experience:
        score += 20
        reasons.append("Professional experience entries detected")
        evidence.append(f"Roles: {[e.title for e in parsed.experience[:3] if e.title]}")

    # Technology overlap in experience
    exp_techs = set()
    for exp in parsed.experience:
        exp_techs.update(exp.technologies)

    jd_techs = {r.keyword for r in jd.requirements if r.category != SkillCategory.SOFT_SKILL}
    if jd_techs:
        overlap = len(exp_techs & jd_techs)
        if overlap >= 3:
            score += 20
            reasons.append(f"Experience includes {overlap} relevant technologies")
        elif overlap > 0:
            score += 10
            reasons.append(f"Experience includes {overlap} relevant technologies")

    return min(score, 100), reasons, evidence


def _extract_total_years(text: str) -> int:
    """Extract total years of experience from resume."""
    # Look for explicit "X years" patterns
    years_matches = re.findall(r"(\d+)\+?\s*years?(?:\s+of\s+experience)?", text.lower())
    if years_matches:
        return max(int(y) for y in years_matches)

    # Try to calculate from date ranges
    date_ranges = re.findall(r"(20\d{2}|19\d{2})\s*[\-–to]+\s*(20\d{2}|19\d{2}|present|current)", text, re.IGNORECASE)
    total = 0
    for start, end in date_ranges:
        try:
            start_year = int(start)
            from datetime import datetime
            end_year = int(end) if end.isdigit() else datetime.now().year
            total += max(0, end_year - start_year)
        except:
            pass

    return min(total, 30)  # Cap at reasonable max


def _score_project_relevance(parsed: ParsedResume, jd: JobDescriptionAnalysis) -> Tuple[int, List[str], List[str]]:
    reasons = []
    evidence = []
    score = 0

    if not parsed.projects:
        reasons.append("No project section detected; project relevance cannot be assessed")
        return 50, reasons, evidence

    jd_techs = {r.keyword.lower() for r in jd.requirements if r.category != SkillCategory.SOFT_SKILL}

    relevant_projects = 0
    for proj in parsed.projects:
        proj_techs = {t.lower() for t in proj.technologies}
        overlap = len(proj_techs & jd_techs)
        if overlap >= 2:
            relevant_projects += 1
            evidence.append(f"Project '{proj.name}': {overlap} matching technologies")

    if relevant_projects >= 3:
        score = 80
        reasons.append(f"{relevant_projects} highly relevant projects found")
    elif relevant_projects >= 1:
        score = 50
        reasons.append(f"{relevant_projects} relevant project(s) found")
    else:
        score = 20
        reasons.append("Projects exist but lack relevant technology overlap")

    if len(parsed.projects) > 0:
        score += min(20, len(parsed.projects) * 5)
        reasons.append(f"Total projects: {len(parsed.projects)}")

    return min(score, 100), reasons, evidence


def _score_education_relevance(parsed: ParsedResume, jd: JobDescriptionAnalysis) -> Tuple[int, List[str], List[str]]:
    reasons = []
    evidence = []
    score = 0

    if not parsed.education:
        reasons.append("No education section found")
        return 50, reasons, evidence  # Neutral if no JD requirement

    if jd.required_education:
        for req_edu in jd.required_education:
            for edu in parsed.education:
                if req_edu.lower() in edu.degree.lower():
                    score += 50
                    reasons.append(f"Education matches requirement: {req_edu}")
                    evidence.append(f"Degree: {edu.degree} from {edu.institution}")
                    break
        if score == 0:
            reasons.append("Education requirements in JD not clearly matched")
    else:
        # The job description sets no education requirement, so this component
        # should not penalize candidates for an unspecified credential.
        score = 100
        reasons.append("No specific education requirement stated in the job description")
        if parsed.education:
            evidence.append(f"Education detected: {parsed.education[0].degree}")

    return min(score, 100), reasons, evidence


def _score_formatting_quality(parsed: ParsedResume) -> Tuple[int, List[str], List[str]]:
    reasons = []
    evidence = []
    score = 0
    text = parsed.raw_text

    # Contact info
    contact_score = 0
    if parsed.contact.email:
        contact_score += 5
        evidence.append("Email present")
    if parsed.contact.phone:
        contact_score += 5
        evidence.append("Phone present")
    if parsed.contact.linkedin:
        contact_score += 5
        evidence.append("LinkedIn present")
    if parsed.contact.github:
        contact_score += 5
        evidence.append("GitHub present")
    score += contact_score

    # Section completeness
    expected_sections = [SectionType.SUMMARY, SectionType.SKILLS, SectionType.EXPERIENCE, SectionType.EDUCATION]
    found_count = sum(1 for s in expected_sections if s in parsed.sections_found)
    if found_count == 4:
        score += 25
        reasons.append("All major sections present")
    elif found_count >= 3:
        score += 15
        reasons.append(f"{found_count} of 4 major sections present")
    else:
        reasons.append(f"Only {found_count} of 4 major sections present")

    # Bullet quality
    all_bullets = []
    for exp in parsed.experience:
        all_bullets.extend(exp.bullet_points)
    if all_bullets:
        weak = [b for b in all_bullets if _is_weak_bullet(b)]
        if len(weak) == 0:
            score += 20
            reasons.append("All bullet points are strong")
        elif len(weak) <= 2:
            score += 10
            reasons.append("Most bullet points are well-structured")
        else:
            reasons.append(f"{len(weak)} bullet points need improvement")

    # Length
    if len(text) > 1000:
        score += 10
        reasons.append("Good content length")
    elif len(text) > 500:
        score += 5
        reasons.append("Adequate content length")
    else:
        reasons.append("Resume content is brief")

    return min(score, 100), reasons, evidence


# =============================================================================
# AI RESUME REWRITER
# =============================================================================

_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert resume writer. Rewrite the provided resume content to be more professional, 
impactful, and tailored to the job description.

CRITICAL RULES:
- ONLY reword existing content. Do NOT invent new technologies, metrics, achievements, or qualifications.
- Preserve all specific technologies, tools, and numbers exactly as stated.
- Use strong action verbs (Engineered, Spearheaded, Optimized, Architected, Delivered, etc.).
- Make content concise, impactful, and results-oriented.
- Do NOT add any job-description keyword unless that exact skill/term is already supported by the ORIGINAL text being rewritten.
- Do NOT add numbers, dates, percentages, scale, outcomes, tools, technologies, employers, or responsibilities.
- Preserve the factual scope and seniority of the original statement.
- If information is missing that would strengthen the rewrite, keep it out and set clarification_needed=true with a clarification_question.

Return JSON with rewrites array matching this schema:
{{
  "rewrites": [
    {{
      "section": "summary|experience|projects|skills",
      "original": "string",
      "improved": "string",
      "explanation": "string",
      "keywords_incorporated": ["string"],
      "clarification_needed": false,
      "clarification_question": null
    }}
  ]
}}"""),
    ("user", "RESUME CONTENT:\n{resume_text}\n\nJOB DESCRIPTION:\n{job_description}\n\nPARSED RESUME SECTIONS:\n{parsed_sections}\n\nRewrite the professional summary, experience bullets, project descriptions, and skills presentation. Return only valid JSON."),
]) if ChatPromptTemplate else None


def rewrite_resume(parsed_resume: ParsedResume, jd_analysis: JobDescriptionAnalysis,
                   keyword_opt: KeywordOptimization) -> ResumeRewrite:
    """Generate AI-powered resume rewrites for all sections."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here" or not ChatGroq or not _REWRITE_PROMPT or not JsonOutputParser:
        return _deterministic_rewrite(parsed_resume, jd_analysis, keyword_opt)

    try:
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=api_key,
            temperature=0.3,
        )
        parser = JsonOutputParser()
        chain = _REWRITE_PROMPT | llm | parser

        # Prepare parsed sections summary
        parsed_sections = {
            "summary": parsed_resume.summary[:500] if parsed_resume.summary else "Not provided",
            "experience": [
                {
                    "title": e.title,
                    "company": e.company,
                    "bullets": e.bullet_points[:5],
                    "technologies": e.technologies
                } for e in parsed_resume.experience[:3]
            ],
            "projects": [
                {
                    "name": p.name,
                    "description": p.description[:300],
                    "technologies": p.technologies
                } for p in parsed_resume.projects[:3]
            ],
            "skills": [s.name for s in parsed_resume.skills if s.category != SkillCategory.SOFT_SKILL][:20],
            "soft_skills": [s.name for s in parsed_resume.skills if s.category == SkillCategory.SOFT_SKILL][:10],
        }

        import json
        result = chain.invoke({
            "resume_text": parsed_resume.raw_text[:6000],
            "job_description": jd_analysis.raw_text[:3000],
            "parsed_sections": json.dumps(parsed_sections, indent=2),
        })

        rewrites = []
        for r in result.get("rewrites", []):
            try:
                original = str(r.get("original", "")).strip()
                improved = str(r.get("improved", "")).strip()
                if not original or not improved or original not in parsed_resume.raw_text:
                    continue
                # Reject a rewrite if it introduces numeric claims absent from
                # that exact source passage.
                source_numbers = set(re.findall(r"\d+(?:[.,]\d+)?%?", original))
                rewritten_numbers = set(re.findall(r"\d+(?:[.,]\d+)?%?", improved))
                if not rewritten_numbers.issubset(source_numbers):
                    continue
                # Report only keywords already evidenced in the source passage.
                reported_keywords = [kw for kw in r.get("keywords_incorporated", []) if str(kw).lower() in original.lower()]
                rewrites.append(RewriteItem(
                    section=SectionType(r.get("section", "experience")),
                    original=original,
                    improved=improved,
                    explanation=str(r.get("explanation", "")),
                    keywords_incorporated=reported_keywords,
                    clarification_needed=bool(r.get("clarification_needed", False)),
                    clarification_question=r.get("clarification_question")
                ))
            except (ValueError, TypeError, KeyError):
                continue

        return ResumeRewrite(rewrites=rewrites)
    except Exception as e:
        print(f"LLM rewrite failed: {e}")
        return _deterministic_rewrite(parsed_resume, jd_analysis, keyword_opt)


def _deterministic_rewrite(parsed_resume: ParsedResume, jd_analysis: JobDescriptionAnalysis,
                            keyword_opt: KeywordOptimization) -> ResumeRewrite:
    """Generate deterministic rewrites without LLM."""
    rewrites: List[RewriteItem] = []

    # Rewrite summary
    if parsed_resume.summary:
        improved = _improve_summary(parsed_resume.summary, parsed_resume, keyword_opt)
        if improved != parsed_resume.summary:
            rewrites.append(RewriteItem(
                section=SectionType.SUMMARY,
                original=parsed_resume.summary[:200],
                improved=improved,
                explanation="Enhanced with stronger opening, added relevant keywords, and improved clarity.",
                keywords_incorporated=_extract_keywords_used(improved, keyword_opt)
            ))

    # Rewrite experience bullets
    for exp in parsed_resume.experience:
        for bullet in exp.bullet_points:
            if _is_weak_bullet(bullet):
                improved = _improve_bullet(bullet, exp.technologies, keyword_opt)
                if improved != bullet:
                    rewrites.append(RewriteItem(
                        section=SectionType.EXPERIENCE,
                        original=bullet,
                        improved=improved,
                        explanation="Replaced passive language with strong action verb; added context from technologies used.",
                        keywords_incorporated=_extract_keywords_used(improved, keyword_opt)
                    ))

    # Rewrite project descriptions
    for proj in parsed_resume.projects:
        if proj.description and len(proj.description) > 30:
            improved = _improve_project_description(proj.description, proj.technologies, keyword_opt)
            if improved != proj.description:
                rewrites.append(RewriteItem(
                    section=SectionType.PROJECTS,
                    original=proj.description[:200],
                    improved=improved,
                    explanation="Improved structure and clarity; incorporated relevant technologies and keywords.",
                    keywords_incorporated=_extract_keywords_used(improved, keyword_opt)
                ))

    # Skills presentation
    tech_skills = [s.name for s in parsed_resume.skills if s.category != SkillCategory.SOFT_SKILL]
    if tech_skills:
        improved_skills = _format_skills_presentation(tech_skills, keyword_opt)
        rewrites.append(RewriteItem(
            section=SectionType.SKILLS,
            original=", ".join(tech_skills[:15]),
            improved=improved_skills,
            explanation="Organized skills by category for better readability and ATS parsing.",
            keywords_incorporated=_extract_keywords_used(improved_skills, keyword_opt)
        ))

    return ResumeRewrite(rewrites=rewrites[:8])


def _improve_summary(original: str, parsed: ParsedResume, keyword_opt: KeywordOptimization) -> str:
    """Improve professional summary."""
    tech_skills = [s.name for s in parsed.skills if s.category != SkillCategory.SOFT_SKILL][:5]
    soft_skills = [s.name for s in parsed.skills if s.category == SkillCategory.SOFT_SKILL][:3]

    high_missing = [k.keyword for k in keyword_opt.high_importance_missing[:3]]

    parts = []
    if tech_skills:
        parts.append(f"Experienced professional with expertise in {', '.join(tech_skills)}")
    if soft_skills:
        parts.append(f"Strong {', '.join(soft_skills)} skills")
    if parsed.experience:
        years = _extract_total_years(parsed.raw_text)
        if years:
            parts.append(f"{years}+ years of experience")

    base = ". ".join(parts) + "."
    # Never synthesize a new profile from inferred skills/years. Keep the
    # candidate's own summary unchanged unless an LLM can safely edit it.
    return original


def _improve_bullet(bullet: str, technologies: List[str], keyword_opt: KeywordOptimization) -> str:
    """Conservatively improve wording without adding facts or metrics."""
    text = bullet.strip().rstrip(".")
    replacements = [
        (r"^responsible for\s+", "Handled "),
        (r"^worked on\s+", "Contributed to "),
        (r"^helped\s+", "Supported "),
        (r"^assisted with\s+", "Supported "),
        (r"^participated in\s+", "Contributed to "),
        (r"^involved in\s+", "Contributed to "),
    ]
    improved = text
    for pattern, replacement in replacements:
        if re.search(pattern, improved, flags=re.IGNORECASE):
            improved = re.sub(pattern, replacement, improved, count=1, flags=re.IGNORECASE)
            break
    if improved and improved[0].islower():
        improved = improved[0].upper() + improved[1:]
    return improved + "." if improved else bullet


def _improve_project_description(description: str, technologies: List[str], keyword_opt: KeywordOptimization) -> str:
    """Normalize punctuation only; do not append inferred claims."""
    cleaned = description.strip()
    if not cleaned:
        return description
    return cleaned if cleaned.endswith((".", "!", "?")) else cleaned + "."


def _format_skills_presentation(skills: List[str], keyword_opt: KeywordOptimization) -> str:
    """Format skills by category."""
    categorized: Dict[SkillCategory, List[str]] = {}
    for skill in skills:
        cat = _get_skill_category(skill)
        if cat not in categorized:
            categorized[cat] = []
        categorized[cat].append(skill)

    # Priority order
    order = [
        SkillCategory.PROGRAMMING_LANGUAGE,
        SkillCategory.FRAMEWORK,
        SkillCategory.DATABASE,
        SkillCategory.CLOUD_PLATFORM,
        SkillCategory.DEVELOPER_TOOL,
        SkillCategory.AI_ML,
        SkillCategory.WEB_TECHNOLOGY,
        SkillCategory.OPERATING_SYSTEM,
    ]

    parts = []
    for cat in order:
        if cat in categorized and categorized[cat]:
            parts.append(f"{cat.value.replace('_', ' ').title()}: {', '.join(sorted(categorized[cat]))}")

    # Add remaining
    for cat, items in categorized.items():
        if cat not in order and items:
            parts.append(f"{cat.value.replace('_', ' ').title()}: {', '.join(sorted(items))}")

    return " | ".join(parts)


def _extract_keywords_used(text: str, keyword_opt: KeywordOptimization) -> List[str]:
    """Extract which JD keywords were used in the rewrite."""
    used = []
    text_lower = text.lower()
    for kw in keyword_opt.found:
        if kw.keyword.lower() in text_lower:
            used.append(kw.keyword)
    for kw in keyword_opt.missing:
        if kw.keyword.lower() in text_lower:
            used.append(kw.keyword)
    return list(set(used))[:10]


# =============================================================================
# MAIN ANALYSIS PIPELINE
# =============================================================================

def analyze_resume_complete(resume_text: str, job_description: str) -> CompleteAnalysisResult:
    """Run complete analysis pipeline."""
    # 1. Parse resume
    parsed_resume = parse_resume(resume_text)

    # 2. Analyze job description
    jd_analysis = analyze_job_description(job_description)

    # 3. Skill gap analysis
    skill_gap = analyze_skill_gap(parsed_resume, jd_analysis)

    # 4. Keyword optimization
    keyword_opt = analyze_keywords(parsed_resume, jd_analysis)

    # 5. Improvement suggestions
    improvements = analyze_improvements(parsed_resume, jd_analysis, skill_gap, keyword_opt)

    # 6. ATS scoring
    ats_score = calculate_ats_score(parsed_resume, jd_analysis, skill_gap, keyword_opt)

    # 7. Resume rewrite
    resume_rewrite = rewrite_resume(parsed_resume, jd_analysis, keyword_opt)

    return CompleteAnalysisResult(
        parsed_resume=parsed_resume,
        jd_analysis=jd_analysis,
        skill_gap=skill_gap,
        keyword_optimization=keyword_opt,
        improvements=improvements,
        ats_score=ats_score,
        resume_rewrite=resume_rewrite
    )


# =============================================================================
# BACKWARD COMPATIBILITY - Original analyze_resume function
# =============================================================================

def analyze_resume(resume_text: str, job_description: str) -> Dict[str, Any]:
    """Backward compatible function returning original format."""
    result = analyze_resume_complete(resume_text, job_description)

    # Convert to old format for UI compatibility
    return {
        "category_scores": [
            {
                "category": c.category,
                "score": c.score,
                "weight": c.weight,
                "points_awarded": int(c.points_awarded),
                "reasons": c.reasons,
                "evidence": c.evidence
            } for c in result.ats_score.category_scores
        ],
        "overall_score": result.ats_score.overall_score,
        "skill_gap": {
            "matching": [s.skill_name for s in result.skill_gap.matching],
            "missing": [s.skill_name for s in result.skill_gap.missing],
            "partial": [s.skill_name for s in result.skill_gap.partial],
            "technical": [s.name for s in result.parsed_resume.skills if s.category != SkillCategory.SOFT_SKILL],
            "soft": [s.name for s in result.parsed_resume.skills if s.category == SkillCategory.SOFT_SKILL],
            "learning_suggestions": [s.recommended_action for s in result.skill_gap.high_priority_missing],
            "match_percentage": result.skill_gap.match_percentage,
            "matching_details": [item.model_dump(mode="json") for item in result.skill_gap.matching],
            "partial_details": [item.model_dump(mode="json") for item in result.skill_gap.partial],
            "missing_details": [item.model_dump(mode="json") for item in result.skill_gap.missing]
        },
        "keywords": {
            "present": [k.keyword for k in result.keyword_optimization.found],
            "missing": [k.keyword for k in result.keyword_optimization.missing],
            "frequent": [k.keyword for k in result.keyword_optimization.found if k.importance == ImportanceLevel.HIGH],
            "terminology": [k.keyword for k in result.keyword_optimization.found],
            "placement_suggestions": result.keyword_optimization.high_importance_missing[0].placement_suggestions if result.keyword_optimization.high_importance_missing else [],
            "match_percentage": result.keyword_optimization.match_percentage,
            "found_details": [item.model_dump(mode="json") for item in result.keyword_optimization.found],
            "missing_details": [item.model_dump(mode="json") for item in result.keyword_optimization.missing],
            "related_details": [item.model_dump(mode="json") for item in result.keyword_optimization.related]
        },
        "strengths": ([f"Relevant skills demonstrated: {', '.join(s.skill_name for s in result.skill_gap.matching[:5])}"] if result.skill_gap.matching else []) + ([f"Projects detected: {len(result.parsed_resume.projects)}"] if result.parsed_resume.projects else []) + ([f"Professional experience entries detected: {len(result.parsed_resume.experience)}"] if result.parsed_resume.experience else []),
        "weaknesses": [s.problem for s in result.improvements.suggestions if s.priority == ImprovementPriority.HIGH][:3],
        "suggestions": [s.recommended_action for s in result.improvements.suggestions],
        "improvement_details": [item.model_dump(mode="json") for item in result.improvements.suggestions],
        "improvements": [
            {
                "original": r.original,
                "improved": r.improved,
                "area": r.section.value
            } for r in result.resume_rewrite.rewrites
        ],
        "explanation": result.ats_score.explanation,
        "formatting_strengths": result.ats_score.category_scores[-1].evidence if result.ats_score.category_scores else []
    }