"""
LangGraph structure for the Math Tutoring Agent.

Defines the StateGraph with nodes, edges, and routing logic.
"""

import dotenv
from datetime import datetime
from typing import Literal
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage

dotenv.load_dotenv(dotenv_path=".env", override=True)

from educational_agent_math_tutor.schemas import MathAgentState
from educational_agent_math_tutor.nodes import (
    start_node,
    check_answer_node,
    handle_step_explanation_node,
    assess_student_response,
    concept_node,
    re_ask_start_questions_node,
    assess_approach_node,
    adaptive_solver,
    reflection_node,
    handle_summary_request_node,
    end_node,
)
from educational_agent_math_tutor.input_processor import detect_and_process_input


# ============================================================================
# Node Wrapper for Transition Tracking
# ============================================================================

def create_node_wrapper(node_func, node_name: str):
    """
    Create a wrapper for a node that tracks transitions and detects new user messages.
    
    This wrapper (following reference implementation pattern):
    1. Captures old state before node call
    2. Detects new HumanMessages and MUTATES state directly
    3. Calls the node function
    4. Merges node updates into state
    5. Tracks transitions
    6. Returns the mutated state object
    
    Future Enhancement:
    When adding memory optimization later, you can enhance this wrapper to:
    - Build conversation summaries
    - Populate summary and summary_last_index fields
    
    Args:
        node_func: The actual node function to wrap
        node_name: Name of the node (for tracking)
    
    Returns:
        Wrapped node function
    """
    def wrapped_node(state: MathAgentState):
        print(f"\n{'='*60}")
        print(f"ðŸ”„ TRANSITION TO: {node_name}")
        print(f"{'='*60}")
        print(f"ðŸ“Š Messages count: {len(state.get('messages', []))}")
        
        # CAPTURE OLD STATE
        old_state = state.get("current_state")
        old_last_user_msg = state.get("last_user_msg")
        
        # DETECT AND STORE NEW USER MESSAGE (mutate state directly)
        print(old_last_user_msg)
        messages = state.get("messages", [])
        # print(messages)
        if messages and isinstance(messages[-1], HumanMessage):
            raw_content = messages[-1].content or ""
            
            # PROCESS MULTIMODAL INPUT (image/audio â†’ text)
            processed = detect_and_process_input(raw_content)
            # print(f"############### Processed input: {processed['processed_text']}")
            processed_text = processed["processed_text"]
            
            # If input was an image, update the message content with extracted text
            if processed["input_type"] in ["image_path", "image_base64"]:
                print(f"ðŸ–¼ï¸ Image input detected: {processed['input_type']}")
                print(f"ðŸ“ OCR extracted: {processed_text[:100]}...")
                # Replace image data/path with extracted text in message
                messages[-1].content = processed_text
                text = processed_text
            else:
                text = raw_content
            
            if text and text != old_last_user_msg:
                print(f"ðŸ†• NEW USER MESSAGE DETECTED:")
                print(f"   Old: {old_last_user_msg[:50] if old_last_user_msg else 'None'}...")
                print(f"   New: {text[:50]}...")
                state["last_user_msg"] = text  # âœ… MUTATE state directly
            else:
                print("â„¹ï¸ No change in last_user_msg")
        else:
            print("â„¹ï¸ Last message is not HumanMessage")
        
        # CALL THE NODE FUNCTION
        node_update = node_func(state)
        
        # MERGE NODE UPDATE INTO STATE (reference pattern)
        state.update(node_update)
        
        # CAPTURE NEW STATE AFTER PROCESSING
        new_state = state.get("current_state")
        final_message_count = len(state.get("messages", []))
        
        # TRACK TRANSITION IF STATE CHANGED
        if old_state != new_state and old_state is not None:
            transitions = state.setdefault("node_transitions", [])
            transitions.append({
                "from_node": old_state,
                "to_node": new_state,
                "transition_after_message_index": final_message_count,
                "timestamp": datetime.now().isoformat()
            })
            print(f"ðŸ”„ NODE TRANSITION: {old_state} -> {new_state} after message {final_message_count}")
        
        # RETURN THE MUTATED STATE OBJECT (reference pattern)
        return state
    
    return wrapped_node


# ============================================================================
# Routing Functions
# ============================================================================

def route_after_initial_assessment(state: MathAgentState) -> Literal["concept", "assess_approach"]:
    """
    Route from ASSESSMENT based on whether student knows required concepts.

    Returns:
        "concept" if missing_concepts detected, else "assess_approach"
    """
    missing_concepts = state.get("missing_concepts", [])

    if missing_concepts:
        print(f"ðŸ“š Concepts missing: {missing_concepts}. Routing to CONCEPT node")
        return "concept"
    else:
        print("âœ… All concepts understood. Routing to ASSESS_APPROACH")
        return "assess_approach"


def route_after_check_answer(state: MathAgentState) -> Literal["check_answer", "handle_step_explanation", "assessment"]:
    """
    Route from CHECK_ANSWER node.

    - awaiting_step_explanation=True  â†’ student answered correctly â†’ ask about steps
    - start_attempt_count >= 2        â†’ two wrong attempts â†’ normal flow
    - else                            â†’ retry (wrong attempt 1)
    """
    if state.get("awaiting_step_explanation", False):
        print("âœ… Correct answer â€” routing to HANDLE_STEP_EXPLANATION")
        return "handle_step_explanation"
    elif state.get("start_attempt_count", 0) >= 2:
        print("âŒ Two wrong attempts â€” routing to ASSESSMENT")
        return "assessment"
    else:
        print("ðŸ”„ Wrong attempt 1 â€” looping back to CHECK_ANSWER for retry")
        return "check_answer"


def route_after_step_explanation(state: MathAgentState) -> Literal["assess_approach", "reflection"]:
    """
    Route from HANDLE_STEP_EXPLANATION.

    - wants_step_explanation=True  â†’ ask approach â†’ ASSESS_APPROACH (student already correct, skip concept check)
    - wants_step_explanation=False â†’ skip to REFLECTION â†’ END
    """
    if state.get("wants_step_explanation", False):
        print("ðŸ“š Student wants explanation â€” routing to ASSESS_APPROACH")
        return "assess_approach"
    else:
        print("â­ï¸ Student wants to skip â€” routing to REFLECTION")
        return "reflection"



def route_after_concept(state: MathAgentState) -> Literal["concept", "re_ask"]:
    """
    Route from CONCEPT node.
    
    Returns:
        "concept" - if student needs retry OR more concepts to teach (self-loop)
        "re_ask" - if all concepts taught
    """
    missing_concepts = state.get("missing_concepts", [])
    
    if missing_concepts:
        # Still have concepts to teach (or retrying current concept)
        print(f"ðŸ“š Remaining concepts: {missing_concepts}. Looping back to CONCEPT")
        return "concept"
    else:
        # All concepts taught
        print("âœ… All concepts taught. Routing to RE_ASK")
        return "re_ask"


def should_continue_solving(state: MathAgentState) -> Literal["reflection", "assess_approach", "adaptive_solver"]:
    """
    Route from ADAPTIVE_SOLVER based on whether problem is solved and current mode.

    Returns:
        "reflection"      if solved=True
        "adaptive_solver" if mode=="scaffold" (scaffold self-manages step checking)
        "assess_approach" for coach/guided (re-scoring enables mode promotions)
    """
    if state.get("solved", False):
        print("âœ… Problem solved! Routing to REFLECTION")
        return "reflection"
    mode = state.get("mode", "guided")
    if mode == "scaffold":
        print("ðŸªœ Scaffold mode â€” bypassing ASSESS_APPROACH, routing directly to ADAPTIVE_SOLVER")
        return "adaptive_solver"
    print(f"ðŸ”„ Mode={mode} â€” routing to ASSESS_APPROACH for re-scoring")
    return "assess_approach"


# ============================================================================
# Graph Construction
# ============================================================================

def create_graph():
    """
    Create and compile the Math Tutoring Agent graph.
    
    Graph Flow (Option 2 - Simplified):
        START â†’ ASSESSMENT â†’ [concept check]
                  â†“
        [Missing concepts?]
                  â†“ YES                    â†“ NO
              CONCEPT                  ASSESS_APPROACH
                  â†“                          â†“
              RE_ASK â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â†’â”‚
                  â†“
          ASSESS_APPROACH â†’ ADAPTIVE_SOLVER â†’ [loop or REFLECTION] â†’ END
    
    Nodes:
        - START: Load problem and greet student with initial questions
        - ASSESSMENT: Check if student knows required concepts
        - CONCEPT: Teach missing concepts (standalone node, not a mode)
        - RE_ASK: Re-ask START questions after teaching concepts
        - ASSESS_APPROACH: Score Tu/Ta and route to pedagogical mode
        - ADAPTIVE_SOLVER: Execute mode-specific pedagogy (coach/guided/scaffold)
        - REFLECTION: Celebrate success and suggest next steps
    
    Returns:
        Compiled StateGraph with an in-memory checkpointer
    """
    
    # Create the graph
    workflow = StateGraph(MathAgentState)
    
    # Add wrapped nodes
    workflow.add_node("START", create_node_wrapper(start_node, "START"))
    workflow.add_node("CHECK_ANSWER", create_node_wrapper(check_answer_node, "CHECK_ANSWER"))
    workflow.add_node("HANDLE_STEP_EXPLANATION", create_node_wrapper(handle_step_explanation_node, "HANDLE_STEP_EXPLANATION"))
    workflow.add_node("ASSESSMENT", create_node_wrapper(assess_student_response, "ASSESSMENT"))
    workflow.add_node("CONCEPT", create_node_wrapper(concept_node, "CONCEPT"))
    workflow.add_node("RE_ASK", create_node_wrapper(re_ask_start_questions_node, "RE_ASK"))
    workflow.add_node("ASSESS_APPROACH", create_node_wrapper(assess_approach_node, "ASSESS_APPROACH"))
    workflow.add_node("ADAPTIVE_SOLVER", create_node_wrapper(adaptive_solver, "ADAPTIVE_SOLVER"))
    workflow.add_node("REFLECTION", create_node_wrapper(reflection_node, "REFLECTION"))
    workflow.add_node("HANDLE_SUMMARY_REQUEST", create_node_wrapper(handle_summary_request_node, "HANDLE_SUMMARY_REQUEST"))
    workflow.add_node("END", create_node_wrapper(end_node, "END"))
    
    # Define edges
    workflow.set_entry_point("START")

    # START â†’ CHECK_ANSWER (student's first response goes here)
    workflow.add_edge("START", "CHECK_ANSWER")

    # CHECK_ANSWER â†’ conditional
    #   correct            â†’ HANDLE_STEP_EXPLANATION
    #   wrong attempt 1    â†’ CHECK_ANSWER (self-loop for retry)
    #   wrong attempt 2    â†’ ASSESSMENT (normal flow)
    workflow.add_conditional_edges(
        "CHECK_ANSWER",
        route_after_check_answer,
        {
            "check_answer": "CHECK_ANSWER",
            "handle_step_explanation": "HANDLE_STEP_EXPLANATION",
            "assessment": "ASSESSMENT",
        }
    )

    # HANDLE_STEP_EXPLANATION â†’ conditional
    #   wants explanation â†’ ASSESS_APPROACH (student already correct, skip concept check)
    #   skip             â†’ REFLECTION
    workflow.add_conditional_edges(
        "HANDLE_STEP_EXPLANATION",
        route_after_step_explanation,
        {
            "assess_approach": "ASSESS_APPROACH",
            "reflection": "REFLECTION",
        }
    )


    # ASSESSMENT â†’ conditional (CONCEPT or ASSESS_APPROACH)
    # Based on whether student knows required concepts
    workflow.add_conditional_edges(
        "ASSESSMENT",
        route_after_initial_assessment,
        {
            "concept": "CONCEPT",
            "assess_approach": "ASSESS_APPROACH"
        }
    )
    
    # CONCEPT â†’ conditional (CONCEPT or RE_ASK)
    # After teaching concepts, either loop back for more concepts/retries or proceed to RE_ASK
    workflow.add_conditional_edges(
        "CONCEPT",
        route_after_concept,
        {
            "concept": "CONCEPT",  # Self-loop for retries or next concept
            "re_ask": "RE_ASK"
        }
    )
    
    # RE_ASK â†’ ASSESS_APPROACH (always)
    # After re-asking, assess the student's new response
    workflow.add_edge("RE_ASK", "ASSESS_APPROACH")
    
    # ASSESS_APPROACH â†’ `ADAPTIVE_SOLVER` (always)
    # After scoring Tu/Ta, route to appropriate mode
    workflow.add_edge("ASSESS_APPROACH", "ADAPTIVE_SOLVER")
    
    # ADAPTIVE_SOLVER â†’ conditional routing
    # Graph will interrupt after ADAPTIVE_SOLVER for student response
    # - If solved: go to REFLECTION
    # - Else: loop back to ASSESS_APPROACH
    workflow.add_conditional_edges(
        "ADAPTIVE_SOLVER",
        should_continue_solving,
        {
            "reflection": "REFLECTION",
            "assess_approach": "ASSESS_APPROACH",
            "adaptive_solver": "ADAPTIVE_SOLVER",  # Scaffold self-loop: skip ASSESS_APPROACH
        }
    )
    
    # REFLECTION â†’ HANDLE_SUMMARY_REQUEST (always)
    workflow.add_edge("REFLECTION", "HANDLE_SUMMARY_REQUEST")
    workflow.add_edge("HANDLE_SUMMARY_REQUEST", "END")
    workflow.add_edge("END", END)
    
    checkpointer = InMemorySaver()

    graph = workflow.compile(
        checkpointer=checkpointer,
        interrupt_after=["START", "CHECK_ANSWER", "HANDLE_STEP_EXPLANATION", "ASSESSMENT", "ADAPTIVE_SOLVER", "RE_ASK", "CONCEPT", "REFLECTION", "HANDLE_SUMMARY_REQUEST"]
    )

    print("âœ… Math graph compiled successfully")
    print("ðŸ”„ Human-in-the-loop enabled at: START, CHECK_ANSWER, HANDLE_STEP_EXPLANATION, ASSESSMENT, CONCEPT, RE_ASK, ADAPTIVE_SOLVER")
    
    return graph


# ============================================================================
# Graph Instance (for import)
# ============================================================================

# Create the graph instance when module is imported
graph = create_graph()

