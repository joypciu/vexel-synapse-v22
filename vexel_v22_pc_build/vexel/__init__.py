"""Vexel-1.5B v22 (Vexel-Synapse) Edge Multimodal & Multi-Agent Suite."""

from .agent_loop import AgentEpisodeReport, AgentStepRecord, AutonomousAgentLoop, PlanStep
from .agents import (
    AgentCapabilityScope,
    HierarchicalOrchestrator,
    MicroAgentRequest,
    MicroAgentVerdict,
    SpawnedSubAgentCapsule,
    SubAgentBatchResult,
    SubTaskV10,
    TaskResultV10,
    SubTaskV9,
    TaskResultV9,
)
from .blackboard import AgentEventSpan, BlackboardEntry, SharedBlackboard, StateCollisionError
from .benchmark import InferenceBenchmarkReport, run_inference_benchmark
from .config import VexelV9Config
from .export import estimate_kv_cache_mb, export_all_platforms
from .kv_radix import HandoffEnvelope, HybridAgentCache, LatentHandoffBus, RadixKVTreeManager
from .llm_client import LLMResponse, LLMToolCall, OpenAICompatLLMClient, extract_json_object
from .mcp_tools import MCPToolRegistry, MCPToolSpec, redact_secrets, scan_indirect_prompt_injection
from .memory import CompactionReport, ContextFolder, EpisodicSkillMemory, FoldedEpisodeSummary, GrepMatch, HierarchicalContextManager, LosslessGrepLog
from .evo_memory import EvoMemState, MemoryFact, MemoryRelation, ReasoningState
from .dynamic_router import AdaptRouter, DynamicWorkflowStep, RoutingDecision
from .token_pilot import TokenBudgetSnapshot, TokenPilotBudgeter
from .context_hygiene import ContextHygieneManager, HygieneAction, HygieneTurn
from .continuum_state import ActiveMission, ContinuumExecutionState, MissionStep
from .verified_memory import LocallyVerifiedMemoryBank, MemoryAdmissionVerdict, VerifiedMemoryCard
from .mother_ai import MotherAIMemoryBank, TeacherKnowledgeEntry, distill_mother_knowledge_to_student
from .multi_agent import MultiAgentOrchestrator, MultiAgentResult
from .chatbot import ChatMessage, ChatTurnResponse, VexelChatEngine
from .web_ui import VexelWebServer
from .model import VexelV9Model, VexelV9Output
from .neuro_plastic import (
    ConsolidationReport,
    CounterfactualDreamer,
    DreamBranch,
    DreamReplayBuffer,
    NoveltyGatedTTT,
    ReplayTransition,
    TTTUpdateReport,
)
from .os_bridge import (
    ActionCommand, ActionOutcome, ActionType, HeadlessOSSimulatorBridge,
    InteractiveApprovalManager, OSBridgeBase, PendingApproval, RiskLevel,
    SafetyPolicyGate, ScreenSnapshot, UIElement, create_os_bridge,
)
from .pipeline import run_end_to_end_pipeline
from .planner import GoalDecomposer
from .runtime_device import HardwareProfile, configure_cpu_runtime, get_model_device, prepare_model_for_runtime, resolve_device, runtime_autocast
from .tokenizer_grammar import JSONActionGrammarMasker, VexelActionTokenizer
from .weight_grafting import GraftingReport, create_synthetic_hf_checkpoint, graft_pretrained_weights, load_safetensors_dict

__all__ = [
    "VexelV9Config", "VexelV9Model", "VexelV9Output",
    "HybridAgentCache", "RadixKVTreeManager", "LatentHandoffBus", "HandoffEnvelope",
    "OpenAICompatLLMClient", "LLMResponse", "LLMToolCall", "extract_json_object",
    "MultiAgentOrchestrator", "MultiAgentResult",
    "HierarchicalContextManager", "CompactionReport", "EpisodicSkillMemory", "LosslessGrepLog", "GrepMatch", "ContextFolder", "FoldedEpisodeSummary",
    "EvoMemState", "MemoryFact", "MemoryRelation", "ReasoningState",
    "AdaptRouter", "DynamicWorkflowStep", "RoutingDecision",
    "TokenPilotBudgeter", "TokenBudgetSnapshot",
    "ContextHygieneManager", "HygieneAction", "HygieneTurn",
    "ContinuumExecutionState", "ActiveMission", "MissionStep",
    "LocallyVerifiedMemoryBank", "VerifiedMemoryCard", "MemoryAdmissionVerdict",
    "MotherAIMemoryBank", "TeacherKnowledgeEntry", "distill_mother_knowledge_to_student",
    "VexelChatEngine", "ChatMessage", "ChatTurnResponse", "VexelWebServer",
    "CounterfactualDreamer", "DreamBranch", "DreamReplayBuffer", "ReplayTransition",
    "NoveltyGatedTTT", "TTTUpdateReport", "ConsolidationReport",
    "VexelActionTokenizer", "JSONActionGrammarMasker",
    "MCPToolRegistry", "MCPToolSpec", "redact_secrets", "scan_indirect_prompt_injection",
    "SharedBlackboard", "BlackboardEntry", "AgentEventSpan", "StateCollisionError",
    "SubTaskV10", "TaskResultV10",
    "GraftingReport", "create_synthetic_hf_checkpoint", "graft_pretrained_weights", "load_safetensors_dict",
    "AgentCapabilityScope", "SpawnedSubAgentCapsule", "SubAgentBatchResult",
    "HierarchicalOrchestrator", "MicroAgentRequest", "MicroAgentVerdict", "SubTaskV9", "TaskResultV9",
    "AutonomousAgentLoop", "AgentEpisodeReport", "AgentStepRecord", "PlanStep",
    "InferenceBenchmarkReport", "run_inference_benchmark",
    "ActionType", "RiskLevel", "UIElement", "ScreenSnapshot", "ActionCommand", "ActionOutcome",
    "OSBridgeBase", "SafetyPolicyGate", "InteractiveApprovalManager", "PendingApproval",
    "HeadlessOSSimulatorBridge", "create_os_bridge",
    "estimate_kv_cache_mb", "export_all_platforms", "run_end_to_end_pipeline",
    "GoalDecomposer", "HardwareProfile", "resolve_device", "configure_cpu_runtime", "get_model_device", "prepare_model_for_runtime", "runtime_autocast",
]

VexelConfig = VexelV9Config
VexelModel = VexelV9Model
VexelOutput = VexelV9Output
SubTask = SubTaskV10
TaskResult = TaskResultV10
