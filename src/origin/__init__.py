"""Project ORIGIN core components."""

from .attention import positional_encoding, scaled_dot_product_attention
from .character_language_model import CharacterLanguageModel
from .bpe_tokenizer import BPETokenizer
from .byte_bpe_tokenizer import ByteBPETokenizer
from .data_split import split_text_corpus
from .data_quality import filter_training_documents
from .generation import compare_generation_to_references, evaluate_generation, generate_text
from .data_pipeline import TextBatchLoader, clean_text_documents, iter_next_character_samples, split_document_corpus
from .embedding_language_model import EmbeddingLanguageModel
from .multi_head_attention import MultiHeadSelfAttention
from .neural_network import NeuralNetwork
from .perceptron import Perceptron
from .sequence_dataset import create_next_character_samples
from .tokenizer import CharacterTokenizer, EOS_TOKEN
from .transformer_block import TransformerBlock, layer_normalize
from .transformer_language_model import TransformerLanguageModel, encode_contexts
from .training_gate import train_with_quality_gate
from .self_improvement import analyze_model_weaknesses, build_targeted_training_samples, run_self_improvement_cycle, run_self_improvement_campaign
from .experiment_registry import (compare_checkpoints, fingerprint_documents, list_checkpoints, load_training_runs, record_training_run, restore_checkpoint)
from .training_analysis import analyze_overfitting, compare_experiments, export_history_csv, export_training_graphs, load_experiment, save_experiment
from .memory import MemoryStore
from .knowledge import KnowledgeStore
from .instruction_tuning import (create_instruction_samples, evaluate_instruction_model, format_instruction_prompt, generate_instruction_response, train_instructions)
from .memory_generation import generate_memory_augmented_response, compare_memory_augmented_generation
from .conversation import ConversationSession
from .torch_conversation import TorchConversationSession
from .request_router import route_request
from .reasoning import ReasoningEngine
from .reasoning_workflow import (ReasoningWorkflowEngine, validate_reasoning_workflow_plan, topological_reasoning_step_order)
from .truth_verification import (TruthVerificationEngine, create_formal_verification_evaluator, verify_arithmetic_certificate, verify_propositional_certificate)
from .finite_model_verification import FiniteModelVerificationEngine, verify_finite_model_certificate
from .finite_model_search import FiniteModelSearchEngine, verify_finite_model_search_certificate
from .natural_deduction import NaturalDeductionProofChecker, verify_natural_deduction_certificate
from .resolution_prover import ResolutionProver, verify_resolution_certificate
from .natural_deduction_builder import NaturalDeductionProofBuilder, verify_natural_deduction_search_certificate
from .reasoning_benchmark import (validate_reasoning_tasks, load_reasoning_tasks, run_reasoning_benchmark, compare_reasoning_benchmarks, write_reasoning_report)
from .reasoning_promotion import evaluate_reasoning_checkpoint_promotion
from .reasoning_self_improvement import run_reasoning_improvement_cycle
from .reasoning_feedback import (build_reasoning_review_queue, approve_reasoning_feedback_item, collect_approved_reasoning_feedback, write_approved_reasoning_feedback)
from .reasoning_feedback_dataset import (load_approved_feedback_jsonl, prepare_reasoning_feedback_dialogues)
from .reasoning_feedback_training import train_reviewed_reasoning_feedback
from .reasoning_training_cycle import run_reviewed_reasoning_training_cycle
from .reasoning_model_registry import (initialize_reasoning_model_registry, register_eligible_reasoning_candidate, activate_reasoning_checkpoint, rollback_reasoning_checkpoint, load_reasoning_model_registry, verify_reasoning_model_registry)
from .architect_reasoning import create_reasoning_architect_handler
from .architect_model_generation import create_model_backed_revision_generation_pipeline
from .architect_project_analysis import analyze_architect_project, analyze_architect_change_impact, analyze_architect_symbol_impact, analyze_architect_symbols, select_architect_regression_tests
from .reasoning_integration import create_reasoning_origin_assistant
from .reasoning_runtime import OriginRuntime, create_persistent_reasoning_runtime
from .architect_lessons import ArchitectLessonStore, classify_failure
from .architect_improvement import run_architect_improvement_cycle, create_model_backed_improvement_handler
from .origin_assistant import OriginAssistant, create_architect_handler, create_verified_architect_handler, create_improving_verified_architect_handler
from .dialogue_data import (END_TURN_TEXT, validate_dialogues, format_dialogue_prompt, create_dialogue_samples, save_dialogue_dataset, load_dialogue_dataset)
from .dialogue_pipeline import split_dialogues, split_dialogue_file, train_dialogues
from .corpus_ingestion import discover_corpus_files, ingest_corpus, verify_corpus_artifacts
from .prepared_corpus import (
    audit_prepared_corpus_splits,
    iter_cleaned_unique_documents,
    iter_jsonl_documents,
    load_prepared_corpus_splits,
    read_jsonl_documents,
    verify_prepared_corpus_artifacts,
)
from .dialogue_workflow import train_dialogue_file
from .prepared_dialogues import audit_prepared_dialogues, prepare_dialogue_splits, load_prepared_dialogue_splits, verify_prepared_dialogue_artifacts
from .dialogue_sft import train_prepared_dialogues
from .evaluation import evaluate_checkpoint_file, evaluate_dialogue_checkpoint
from .tokenizer_analysis import analyze_tokenizer_efficiency
from .context_analysis import analyze_dialogue_context_coverage
from .hardware import estimate_model_resources, inspect_hardware

__all__ = ["CharacterLanguageModel", "CharacterTokenizer", "EOS_TOKEN", "BPETokenizer", "ByteBPETokenizer", "EmbeddingLanguageModel", "MultiHeadSelfAttention", "NeuralNetwork", "Perceptron", "create_next_character_samples", "positional_encoding", "scaled_dot_product_attention", "split_text_corpus", "TransformerBlock", "TransformerLanguageModel", "encode_contexts", "layer_normalize", "TextBatchLoader", "clean_text_documents", "iter_next_character_samples", "split_document_corpus", "analyze_overfitting", "compare_experiments", "export_history_csv", "export_training_graphs", "load_experiment", "save_experiment", "generate_text", "evaluate_generation", "compare_generation_to_references", "filter_training_documents", "train_with_quality_gate", "compare_checkpoints", "fingerprint_documents", "list_checkpoints", "load_training_runs", "record_training_run", "restore_checkpoint", "analyze_model_weaknesses", "build_targeted_training_samples", "run_self_improvement_cycle", "run_self_improvement_campaign", "build_architect_task_proposals", "verify_reference_solutions", "generate_architect_task_proposals", "evaluate_python_solution_sandboxed", "audit_architect_proposals", "review_architect_proposal", "run_architect_benchmark", "compare_architect_benchmarks", "load_benchmark_report", "write_benchmark_report", "extract_python_code", "generate_architect_solutions", "run_architect_torch_checkpoint_benchmark", "promote_architect_checkpoint", "train_architect_from_reviewed_tasks", "MemoryStore", "KnowledgeStore", "generate_memory_augmented_response", "compare_memory_augmented_generation", "ConversationSession", "TorchConversationSession", "route_request", "ReasoningEngine", "validate_reasoning_tasks", "load_reasoning_tasks", "run_reasoning_benchmark", "compare_reasoning_benchmarks", "write_reasoning_report", "evaluate_reasoning_checkpoint_promotion", "run_reasoning_improvement_cycle", "build_reasoning_review_queue", "approve_reasoning_feedback_item", "collect_approved_reasoning_feedback", "write_approved_reasoning_feedback", "load_approved_feedback_jsonl", "prepare_reasoning_feedback_dialogues", "train_reviewed_reasoning_feedback", "run_reviewed_reasoning_training_cycle", "initialize_reasoning_model_registry", "register_eligible_reasoning_candidate", "activate_reasoning_checkpoint", "rollback_reasoning_checkpoint", "load_reasoning_model_registry", "verify_reasoning_model_registry", "create_reasoning_architect_handler", "create_model_backed_revision_generation_pipeline", "analyze_architect_project", "analyze_architect_change_impact", "analyze_architect_symbol_impact", "analyze_architect_symbols", "analyze_architect_symbol_impact", "select_architect_regression_tests", "create_reasoning_origin_assistant", "OriginRuntime", "create_persistent_reasoning_runtime", "ArchitectLessonStore", "classify_failure", "run_architect_improvement_cycle", "create_model_backed_improvement_handler", "OriginAssistant", "create_architect_handler", "create_verified_architect_handler", "create_improving_verified_architect_handler", "END_TURN_TEXT", "validate_dialogues", "format_dialogue_prompt", "create_dialogue_samples", "save_dialogue_dataset", "load_dialogue_dataset", "create_instruction_samples", "evaluate_instruction_model", "format_instruction_prompt", "generate_instruction_response", "train_instructions", "split_dialogues", "split_dialogue_file", "train_dialogues", "discover_corpus_files", "ingest_corpus", "verify_corpus_artifacts", "audit_prepared_corpus_splits", "iter_cleaned_unique_documents", "iter_jsonl_documents", "load_prepared_corpus_splits", "read_jsonl_documents", "verify_prepared_corpus_artifacts", "train_dialogue_file", "evaluate_checkpoint_file", "evaluate_dialogue_checkpoint", "analyze_tokenizer_efficiency", "analyze_dialogue_context_coverage", "audit_prepared_dialogues", "prepare_dialogue_splits", "load_prepared_dialogue_splits", "train_prepared_dialogues", "estimate_model_resources", "inspect_hardware", "TruthVerificationEngine", "create_formal_verification_evaluator", "verify_arithmetic_certificate", "verify_propositional_certificate", "FiniteModelVerificationEngine", "verify_finite_model_certificate", "FiniteModelSearchEngine", "verify_finite_model_search_certificate"]

from .task_proposals import build_architect_task_proposals, verify_reference_solutions, generate_architect_task_proposals

from .sandbox_runner import evaluate_python_solution_sandboxed
from .proposal_review import audit_architect_proposals, review_architect_proposal

from .architect_benchmark import (run_architect_benchmark, compare_architect_benchmarks, load_benchmark_report, write_benchmark_report)

from .architect_benchmark import (extract_python_code, generate_architect_solutions, run_architect_torch_checkpoint_benchmark)

from .architect_benchmark import promote_architect_checkpoint

from .architect_training import train_architect_from_reviewed_tasks

__all__ += ["NaturalDeductionProofChecker", "verify_natural_deduction_certificate"]

__all__ += ["ResolutionProver", "verify_resolution_certificate"]

__all__ += ["NaturalDeductionProofBuilder", "verify_natural_deduction_search_certificate"]

from .first_order_horn import FirstOrderHornProver, verify_first_order_horn_certificate

__all__ += ["FirstOrderHornProver", "verify_first_order_horn_certificate"]

from .proof_workflow import ProofWorkflow, verify_proof_workflow_checkpoint

__all__ += ["ProofWorkflow", "verify_proof_workflow_checkpoint"]

__all__ += ["verify_prepared_dialogue_artifacts"]

__all__ += ["ReasoningWorkflowEngine", "validate_reasoning_workflow_plan", "topological_reasoning_step_order"]
