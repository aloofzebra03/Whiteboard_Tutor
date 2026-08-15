# shared_utils.py
"""
Shared utilities for educational agents.
Contains common helper functions used by both traditional nodes and simulation nodes.
"""

import os
import json
import re
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
from collections import defaultdict
import dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
# from langchain_groq import ChatGroq

# from educational_agent_v1.config_rag import concept_pkg
# from educational_agent_v1.Creating_Section_Text.retriever import retrieve_docs
# from educational_agent_v1.Filtering_GT.filter_utils import filter_relevant_section
# from educational_agent_v1.Creating_Section_Text.schema import NextSectionChoice


dotenv.load_dotenv(dotenv_path=".env", override=True)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

class MinuteLimitExhaustedError(RuntimeError):
    pass

class DayLimitExhaustedError(RuntimeError):
    pass

# Type alias for AgentState - flexible to work with different state structures
AgentState = Dict[str, Any]


def normalize_llm_content(content: Any) -> str:
    """
    Return user-visible text from LangChain model content.

    Some Google/Gemma responses arrive as content parts, for example:
    [{"type": "thinking", ...}, {"type": "text", "text": "..."}].
    The application nodes expect a plain string, so keep text parts and drop
    thinking parts before callers use string methods like .strip().
    """
    if isinstance(content, str):
        return content
    if content is None:
        return ""

    if isinstance(content, dict):
        part_type = str(content.get("type", "")).lower()
        if part_type == "thinking":
            return ""
        if content.get("text") is not None:
            return str(content["text"])
        if content.get("content") is not None:
            return normalize_llm_content(content["content"])
        return ""

    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and str(part.get("type", "")).lower() == "thinking":
                continue
            text = normalize_llm_content(part)
            if text:
                parts.append(text)
        return "\n".join(parts)

    return str(content)


def normalize_llm_response(response):
    """Ensure LangChain response.content is a string while preserving metadata."""
    if isinstance(getattr(response, "content", None), str):
        return response

    normalized_content = normalize_llm_content(getattr(response, "content", ""))
    try:
        response.content = normalized_content
        return response
    except Exception:
        if hasattr(response, "model_copy"):
            return response.model_copy(update={"content": normalized_content})
        if hasattr(response, "copy"):
            return response.copy(update={"content": normalized_content})
        return AIMessage(content=normalized_content)

# â”€â”€â”€ Autosuggestion Pool Constants (Single Source of Truth) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

# Positive affirmations - student understands/agrees
POSITIVE_POOL = [
    "I understand, continue",
    "Yes, got it",
    "That makes sense",
    "Let's proceed further",
    "I'm following along",
    None
]

# Negative/uncertainty - student confused/needs help
NEGATIVE_POOL = [
    "I'm not sure",
    "I don't know",
    "I'm confused",
    "Not very clear",
    "Can you explain differently?"
]

# Special handling - triggers handler logic
SPECIAL_HANDLING_POOL = [
    "Can you give me a hint?",
    "Can you explain that simpler?",
    "Give me an example"
]

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _extract_json_from_str(s: str):
    """
    Try to extract a JSON object from a single string.
    Returns the JSON string on success, or None if not found.

    Scans every '{' in the string as a potential JSON start, validates each
    candidate with json.loads, and returns the first that parses cleanly.
    This avoids false positives like bare '{word}' patterns in reasoning text.
    """
    s = s.strip()

    # Strategy 1: Fenced code block (```json {...} ``` or ``` {...} ```)
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        candidate = m.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    # Strategy 2: Try every '{' as a potential JSON start, validate each candidate
    i = 0
    while i < len(s):
        if s[i] != "{":
            i += 1
            continue
        # Attempt to find the matching '}' for this '{'
        start = i
        depth = 0
        in_str = False
        esc = False
        j = start
        while j < len(s):
            ch = s[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = s[start:j + 1].strip()
                        try:
                            json.loads(candidate)
                            return candidate
                        except json.JSONDecodeError:
                            break  # This start '{' doesn't yield valid JSON; try next
            j += 1
        i += 1  # Advance past this '{' and try the next one

    return None


def extract_json_block(text) -> str:
    """
    Extract JSON from text, handling various formats including markdown code blocks.

    Tries the following strategies in order:
    1. If input is a list (e.g. gemma-4-31b-it thinking + answer parts), scan
       each part individually from last to first â€” this avoids picking up
       bare ``{...}`` patterns from reasoning/thinking blocks.
    2. Fenced code block with optional 'json' language tag
    3. First balanced JSON object that is valid JSON
    4. Return original text (let parser raise error)

    Args:
        text: Raw text (str) or list of content parts (e.g. from models that
              return reasoning + answer as separate blocks) that may contain JSON.

    Returns:
        Extracted JSON string or original text if no JSON found
    """
    if isinstance(text, list):
        # Normalise each part to a string
        parts = [
            part if isinstance(part, str) else (part.get("text", "") if isinstance(part, dict) else str(part))
            for part in text
        ]
        # Scan from last part to first â€” the answer is typically the final element
        for part in reversed(parts):
            result = _extract_json_from_str(part)
            if result is not None:
                print(f"ðŸŽ¯ JSON extracted from list part (reversed scan)")
                return result
        # Fallback: join all parts and try once more
        text = "\n".join(parts)

    result = _extract_json_from_str(text)
    if result is not None:
        print(f"ðŸŽ¯ JSON extracted from text")
        return result

    # No JSON found â€” return original so parser can raise a meaningful error
    print("âš ï¸ No JSON found in text, returning original")
    return text if isinstance(text, str) else str(text)


def get_llm(
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.5,
) -> ChatGoogleGenerativeAI:
    """Build the local Gemini client from explicit values or environment variables."""
    if api_key is None:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY_1")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is not configured")

    model = model or os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")

    return ChatGoogleGenerativeAI(
        model=model,
        api_key=api_key,
        temperature=temperature,
    )


def invoke_llm_with_fallback(messages: List, operation_name: str = "LLM call"):
    """Invoke the single locally configured Gemini model and normalize its response."""
    selected_model = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")
    llm = get_llm(model=selected_model)

    try:
        response = normalize_llm_response(llm.invoke(messages))
        print(f"✅ {operation_name} - Success with model: {selected_model}")
        return response
    except Exception as e:
        print(f"❌ {operation_name} - Failed with model: {selected_model}. Error: {str(e)}")
        raise


def translate_if_kannada(state: AgentState, content: str) -> str:
    """English-only compatibility shim for copied teaching nodes."""
    return content

def add_ai_message_to_conversation(state: AgentState, content: str):
    """
    Add AI message to conversation.
    The compatibility transform is applied by copied callers before this helper.
    """
    state["messages"].append(AIMessage(content=content))
    print(f"ðŸ“ Added AI message to conversation: {content[:50]}...")


def add_system_message_to_conversation(state: AgentState, content: str):
    """Add System message to conversation after successful processing."""
    state["messages"].append(SystemMessage(content=content))
    print(f"ðŸ“ Added System message to conversation: {content[:50]}...")


def llm_with_history(state: AgentState, final_prompt: str):
    # ðŸ” LLM INVOCATION - INPUT ðŸ”
    print("=" * 70)
    print("ðŸ¤– LLM INVOCATION - STARTED")
    print("=" * 70)
    print(f"ðŸ“ PROMPT_LENGTH: {len(final_prompt)} characters")
    print(f"ðŸ“ PROMPT_PREVIEW: {final_prompt}...")
    print("=" * 70)
    
    # Send the final prompt directly as a human message
    # Note: The final_prompt already contains conversation history via build_prompt_from_template
    request_msgs = [HumanMessage(content=final_prompt)]
    
    # Use the centralized invoke function - tracker will select optimal model
    resp = invoke_llm_with_fallback(request_msgs, operation_name="LLM with history")
    
    # ðŸ” LLM INVOCATION - OUTPUT ðŸ”
    print("ðŸ¤– LLM INVOCATION - COMPLETED")
    print(f"ðŸ“¤ RESPONSE_LENGTH: {len(resp.content)} characters")
    print(f"ðŸ“¤ RESPONSE_PREVIEW: {resp.content[:200]}...")
    print(f"ðŸ“Š RESPONSE_TYPE: {type(resp).__name__}")
    print("=" * 70)
    
    # DO NOT append to messages here - let the calling node handle it after parsing
    return resp


def build_conversation_history(state: AgentState) -> str:
    conversation = state.get("messages", [])
    history_text = ""
    
    for msg in conversation:
        if isinstance(msg, HumanMessage) and msg.content == "__start__":
            continue
        elif isinstance(msg, HumanMessage):
            history_text += f"Student: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history_text += f"Agent: {msg.content}\n"
        elif isinstance(msg, SystemMessage):
            history_text += f"System: {msg.content}\n"
    
    return history_text.strip()


def build_prompt_from_template(system_prompt: str, state: AgentState, 
                             include_last_message: bool = False, 
                             include_instructions: bool = False,
                             parser=None) -> str:
    
    # Add language instruction
    if state.get("is_kannada", False):
        system_prompt += "\n\nIMPORTANT: You must respond ONLY in Kannada language. All your responses must be in Kannada script, not English."
    else:
        system_prompt += "\n\nIMPORTANT: You must respond ONLY in English. All your responses must be in English, not Kannada or any other language."
    
    # Build the template string based on what we need
    template_parts = ["{system_prompt}"]
    template_vars = ["system_prompt"]
    
    # Add history if available
    history = build_conversation_history(state)
    if history:
        template_parts.append("\n\nConversation History:\n{history}")
        template_vars.append("history")
    
    # Add last user message if requested
    if include_last_message and state.get("last_user_msg"):
        template_parts.append("\n\nStudent's Latest Response: {last_user_message}")
        template_vars.append("last_user_message")
    
    # Add instructions at the end if requested
    if include_instructions and parser:
        template_parts.append("\n\n{instructions}")
        template_vars.append("instructions")
    
    # Create the template
    template_string = "".join(template_parts)
    prompt_template = PromptTemplate(
        input_variables=template_vars,
        template=template_string
    )
    
    # Prepare the values
    template_values = {"system_prompt": system_prompt}
    
    if history:
        template_values["history"] = history
    
    if include_last_message and state.get("last_user_msg"):
        template_values["last_user_message"] = state["last_user_msg"]
    
    if include_instructions and parser:
        template_values["instructions"] = parser.get_format_instructions()
    
    # Format the prompt
    return prompt_template.format(**template_values)


def build_prompt_from_template_optimized(system_prompt: str, state: AgentState, 
                                       include_last_message: bool = False, 
                                       include_instructions: bool = False,
                                       parser=None, current_node: str = None,
                                       include_autosuggestions: bool = False) -> str:
    
    # Add language instruction
    if state.get("is_kannada", False):
        system_prompt += "\n\nIMPORTANT: You must respond ONLY in Kannada language. All your responses must be in Kannada script, not English."
    else:
        system_prompt += "\n\nIMPORTANT: You must respond ONLY in English. All your responses must be in English, not Kannada or any other language."
    
    # Build the template string based on what we need
    template_parts = ["{system_prompt}"]
    template_vars = ["system_prompt"]
    
    # SIMPLIFIED: Just take the last 4 messages from state['messages']
    # This replaces the complex node-aware history building that was here before
    messages = state.get("messages", [])
    
    # Take last 4 messages (or fewer if less than 4 messages exist)
    last_n_messages = messages[-4:] if len(messages) > 4 else messages
    
    # Build history text from these messages
    history = ""
    for msg in last_n_messages:
        if isinstance(msg, HumanMessage) and msg.content == "__start__":
            continue
        elif isinstance(msg, HumanMessage):
            history += f"Student: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history += f"Agent: {msg.content}\n"
        elif isinstance(msg, SystemMessage):
            history += f"System: {msg.content}\n"
    
    history = history.strip()
    
    # # COMMENTED OUT: Complex node-aware history building (original implementation)
    # # Call history building functions once and reuse the result
    # if current_node:
    #     history = build_node_aware_conversation_history(state, current_node)
    # else:
    #     # Fall back to regular history if no current_node provided
    #     history = build_conversation_history(state)
    
    # Add history to template if available
    if history:
        template_parts.append("\n\nConversation History:\n{history}")
        template_vars.append("history")
    
    # Add last user message if requested
    if include_last_message and state.get("last_user_msg"):
        print("=====================================================")
        print("Adding last user message to prompt template")
        print("Last user message:", state["last_user_msg"])
        print("=====================================================")
        template_parts.append("\n\nStudent's Latest Response: {last_user_message}")
        template_vars.append("last_user_message")
    
    # Add autosuggestion instructions BEFORE format instructions for pedagogical nodes
    if include_autosuggestions and parser and current_node in ["APK", "CI", "GE", "AR", "TC", "RLC"]:
        # Use imported pool constants for prompt generation
        positive_pool = POSITIVE_POOL
        negative_pool = NEGATIVE_POOL
        special_handling_pool = SPECIAL_HANDLING_POOL
        
        # Get student level and corresponding description
        student_level = state.get("student_level", "medium")
        level_descriptions = {
            "low": "struggling student who needs extra scaffolding, simpler language, and encouragement",
            "medium": "average student progressing normally who needs moderate guidance",
            "advanced": "excelling student ready for deeper challenges and critical thinking"
        }
        level_desc = level_descriptions.get(student_level, level_descriptions["medium"])
        
        template_parts.append(f"""\n\nIMPORTANT - Autosuggestion Generation:

ANALYZE THE CONVERSATION CONTEXT:
- Review the conversation history above carefully
- Consider your current feedback/message that you're about to send
- Determine if your message is a QUESTION or contains "let me think"
- Select autosuggestions that make sense given where the student is in their learning journey
- Make suggestions relevant to what you just explained or asked

ðŸš¨ CRITICAL: QUESTION/THINKING DETECTION ðŸš¨
IF your feedback contains ANY of the following:
  â€¢ A direct question to the student (e.g., "Can you tell me..?", "What do you think..?", "Why does..?")
  â€¢ The phrase "let me think"
  â€¢ Asking student to explain, describe, or answer something

THEN you MUST:
  â€¢ Set positive_autosuggestion = null/None (not a string, use JSON null)
  â€¢ Set dynamic_autosuggestion = null/None (not a string, use JSON null)
  â€¢ Only provide negative_autosuggestion and special_handling_autosuggestion

Reason: When asking questions, we don't want suggestions like "I understand" or exploratory prompts that might distract from answering the question.

SELECTION RULES:

1. **positive_autosuggestion** - CONDITIONAL:
   
   IF your message is NOT a question and does NOT contain "let me think":
       
   - Pick the most contextually appropriate positive/affirmative option from the list below:
     â†’ Select EXACTLY ONE from positive pool: {positive_pool}
     âš ï¸ WARNING: Only choose from the positive pool above, even if student is confused!
     â†’ Pick the most contextually appropriate positive/affirmative option
     â†’ These represent what a student COULD say if they understand/agree
   
   IF your message IS a question OR contains "let me think":
     â†’ Set to null/Select None (JSON null, not string "null")
   
2. **negative_autosuggestion** - ALWAYS REQUIRED:
   - Pick the most contextually appropriate negative/uncertain option from the list below:
   â†’ Select EXACTLY ONE from negative pool: {negative_pool}
       âš ï¸ WARNING: Only choose from the negative pool above, even if student is confused!
   â†’ Pick the most contextually appropriate negative/uncertain option
   â†’ These represent what a student COULD say if they're confused or need help
   
3. **special_handling_autosuggestion** - ALWAYS REQUIRED:
   â†’ Select EXACTLY ONE from special handling pool: {special_handling_pool}
   â†’ This will trigger special pedagogical intervention (hints, examples, simpler explanation)
   â†’ Choose based on what type of help would be most useful given your current message:
     â€¢ "Can you give me a hint?" - for nudging without revealing answer
     â€¢ "Can you explain that simpler?" - for complex explanations
     â€¢ "Give me an example" - for abstract concepts
   
4. **dynamic_autosuggestion** - CONDITIONAL:
   
   IF your message is NOT a question and does NOT contain "let me think":
     â†’ Generate EXACTLY ONE unique exploratory suggestion (12-15 words max):
       â€¢ Must be contextually relevant to the CURRENT conversation and your message
       â€¢ Should point to a specific unexplored aspect related to what you just explained
       â€¢ Should nudge student to think about a related concept/application/implication
       â€¢ Must be DIFFERENT from all pool suggestions above
       â€¢ Use noun-phrase or question format that evokes curiosity
       
       Adjust depth based on student level ({student_level} - {level_desc}):
       
       â€¢ low: Concrete, visible aspects
         - Focus on: where it happens, what is used/made, which part does it
         - Example: "Where exactly in the leaf does this happen?"
         - Avoid: abstraction, complex variations, dependencies
       
       â€¢ medium: Cause-effect, constraints
         - Focus on: why needed, what enables/prevents, usefulness, limitations
         - Example: "Why only green parts of a plant can do this"
         - Balance: not too simple, not overly complex
       
       â€¢ advanced: Dependencies, variations, implications
         - Focus on: how changes affect outcomes, limiting factors, broader impact
         - Example: "How changes in sunlight intensity affect the rate"
         - Encourage: critical thinking about relationships and constraints
   
   IF your message IS a question OR contains "let me think":
     â†’ Set to null/None (JSON null, not string "null")

CRITICAL CONTEXT AWARENESS:
- First, check if your feedback is a question â†’ if yes, set positive and dynamic to null
- If you just explained something complex â†’ lean towards selecting confused/uncertain options for negative
- If student just answered correctly â†’ this is explanatory feedback, provide all 4 suggestions
- If you're asking a challenging question â†’ positive and dynamic must be null, only negative and special
- If you're providing encouragement â†’ this is feedback, provide all 4 suggestions
- Make suggestions relate to the CURRENT pedagogical moment in the conversation

REMEMBER:
- Questions/"let me think" â†’ 2 suggestions (negative + special), positive and dynamic are null
- Explanations/Feedback â†’ 4 suggestions (positive + negative + special + dynamic)
-Remember to choose autosuggestions only from the list given in output schema even though language may not match.
- Set as None""")

    
    # Add instructions at the end if requested
    if include_instructions and parser:
        template_parts.append("\n\n{instructions}")
        template_vars.append("instructions")
    
    # Create the template
    template_string = "".join(template_parts)
    prompt_template = PromptTemplate(
        input_variables=template_vars,
        template=template_string
    )
    
    # Prepare the values
    template_values = {"system_prompt": system_prompt}
    
    # Add history if available (already computed above)
    if history:
        template_values["history"] = history
    
    if include_last_message and state.get("last_user_msg"):
        template_values["last_user_message"] = state["last_user_msg"]
    
    if include_instructions and parser:
        template_values["instructions"] = parser.get_format_instructions()
    
    # Format the prompt
    return prompt_template.format(**template_values)


def get_ground_truth(concept: str, section_name: str) -> str:
    # """Retrieve ground truth content for a given concept and section."""
    # try:
    #     # ðŸ” GROUND TRUTH RETRIEVAL - INPUT ðŸ”
    #     print("=" * 70)
    #     print("ðŸ“š GROUND TRUTH RETRIEVAL - STARTED")
    #     print("=" * 70)
    #     print(f"ðŸŽ¯ CONCEPT: {concept}")
    #     print(f"ðŸ“‹ SECTION_NAME: {section_name}")
    #     print("=" * 70)
        
    #     # Build a minimal NextSectionChoice object; other fields are dummy since retriever only uses section_name
    #     params = NextSectionChoice(
    #         section_name=section_name,
    #         difficulty=1,
    #         board_exam_importance=1,
    #         olympiad_importance=1,
    #         avg_study_time_min=1,
    #         interest_evoking=1,
    #         curiosity_evoking=1,
    #         critical_reasoning_needed=1,
    #         inquiry_learning_scope=1,
    #         example_availability=1,
    #     )
    #     docs = retrieve_docs(concept, params)
    #     combined = [f"# Page: {d.metadata['page_label']}\n{d.page_content}" for d in docs]
    #     full_doc = "\n---\n".join(combined)
    #     result = filter_relevant_section(concept, section_name, full_doc)
        
    #     # ðŸ” GROUND TRUTH RETRIEVAL - OUTPUT ðŸ”
    #     print("ðŸ“š GROUND TRUTH RETRIEVAL - COMPLETED")
    #     print(f"ðŸ“„ DOC_COUNT: {len(docs)} documents")
    #     print(f"ðŸ“ FULL_DOC_LENGTH: {len(full_doc)} characters")
    #     print(f"ðŸ“ FILTERED_LENGTH: {len(result)} characters")
    #     print(f"ðŸ“„ RESULT_PREVIEW: {result[:300]}...")
    #     print("=" * 70)
        
    #     return result
    # except Exception as e:
    #     print(f"Error retrieving ground truth for {concept} - {section_name}: {e}")
    #     raise
    return ""


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Concept-to-JSON mapping cache
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_CONCEPT_TO_FILE_MAP = None  # Cache for concept-to-file mapping

# Concept alias mapping - maps display names to actual JSON concept names
# This handles cases where the user-facing name differs from the JSON key
_CONCEPT_ALIAS_MAP = {
    "pendulum and its time period": "measurement of time",
    # Add more aliases as needed
}

# Hardcoded section key mapping - covers all possible variations across JSON files
_SECTION_KEY_MAPPING = {
    # Concept definition/description
    "concept definition": ["description", "Description", "desc"],
    
    # Explanation with analogies/intuition
    "explanation (with analogies)": [
        "intuition_logical_flow", 
        "Intuition_Logical_Flow", 
        "Intuition / Logical Flow",
        "intuition / logical flow",
        "Intuition/Logical Flow"
    ],
    
    # Detailed information
    "details (facts, sub-concepts)": ["detail", "Detail", "details", "Details"],
    
    # MCQs - multiple choice questions
    "mcqs": [
        "open_ended_mcqs", 
        "Open-Ended_MCQs", 
        "Open-Ended MCQs",
        "open-ended mcqs",
        "Open Ended MCQs",
        "mcqs",
        "MCQs"
    ],
    
    # Real-life applications
    "real-life application": [
        "real_life_applications", 
        "Real-Life_Applications", 
        "Real-Life Applications",
        "real life applications",
        "Real Life Applications",
        "real-life applications"
    ],
    
    # Working/how it works
    "working": ["working", "Working", "how_it_works", "How_It_Works"],
    
    # Critical thinking
    "critical thinking": [
        "critical_thinking", 
        "Critical_Thinking",
        "critical thinking",
        "Critical Thinking"
    ],
    
    # Key topics from textbook
    "key topics": [
        "key_topics_from_the_textbook",
        "Key_Topics_from_the_Textbook",
        "Key Topics from the Textbook",
        "key topics from the textbook",
        "key_topics",
        "Key_Topics",
        "Key Topics from Textbook"
    ],
    
    # Exam-oriented questions
    "exam questions": [
        "exam_oriented_questions",
        "Exam-Oriented_Questions",
        "Exam-Oriented Questions",
        "exam oriented questions",
        "Exam Oriented Questions"
    ],
    
    # Cross-concept critical thinking
    "cross-concept thinking": [
        "cross_concept_critical_thinking",
        "Cross-Concept_Critical_Thinking",
        "Cross-Concept Critical Thinking",
        "cross concept critical thinking"
    ],
    
    # Relation between sub-concepts
    "relations": [
        "relation_between_sub_concepts",
        "Relation_Between_Sub-Concepts",
        "Relation Between Sub-Concepts",
        "relation between sub-concepts"
    ],
    
    # What-if scenarios
    "what-if scenarios": [
        "what_if_scenarios",
        "What-if_Scenarios",
        "What-If Scenarios",
        "what if scenarios"
    ],
}

def _build_concept_to_file_mapping() -> Dict[str, str]:
    """
    Auto-scan science_jsons folder and build concept-to-file mapping dynamically.
    This eliminates manual maintenance - just update JSON files and mapping stays current.
    
    Returns:
        Dict mapping concept names (lowercase) to their JSON file paths
    """
    global _CONCEPT_TO_FILE_MAP
    
    if _CONCEPT_TO_FILE_MAP is not None:
        return _CONCEPT_TO_FILE_MAP
    
    import glob
    
    mapping = {}
    science_jsons_dir = str(PROJECT_ROOT / "science_jsons")
    
    # Scan all .json files in science_jsons folder
    json_pattern = os.path.join(science_jsons_dir, "*.json")
    json_files = glob.glob(json_pattern)
    
    print(f"ðŸ” Scanning {len(json_files)} JSON files in {science_jsons_dir}/")
    
    total_concepts = 0
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract concepts from the "concepts" array
            if "concepts" in data and isinstance(data["concepts"], list):
                for concept_obj in data["concepts"]:
                    concept_name = concept_obj.get("concept", "").strip()
                    if concept_name:
                        # Store with lowercase key for case-insensitive lookup
                        concept_key = concept_name.lower()
                        mapping[concept_key] = json_file
                        total_concepts += 1
        except Exception as e:
            print(f"âš ï¸ Error reading {json_file}: {e}")
            continue
    
    # Add default fallback (use first file if available)
    if json_files:
        mapping["_default"] = json_files[0]
    
    _CONCEPT_TO_FILE_MAP = mapping
    print(f"âœ… Auto-loaded mapping for {total_concepts} concepts from {len(json_files)} files")
    
    return mapping


def get_all_available_concepts() -> List[str]:
    """
    Get list of all available concepts from the mapping.
    
    Returns:
        List of concept names (properly capitalized for display)
    """
    mapping = _build_concept_to_file_mapping()
    
    # Get all concept keys except the default
    concepts = [key for key in mapping.keys() if key != "_default"]
    
    # Sort alphabetically for better UX
    concepts.sort()
    
    return concepts


def _extract_concept_data_from_json(data: dict, concept: str) -> Optional[dict]:
    """
    Extract concept data from JSON with structure: {"concepts": [{...}, ...]}.
    
    Args:
        data: The loaded JSON data
        concept: The concept name to find
    
    Returns:
        The concept data dict or None if not found
    """
    concept_lower = concept.lower().strip()
    
    # Structure: {"concepts": [{...}, ...]}
    if "concepts" in data and isinstance(data["concepts"], list):
        for concept_data in data["concepts"]:
            concept_name = concept_data.get("concept", concept_data.get("Concept", ""))
            if concept_name.lower().strip() == concept_lower:
                return concept_data
    
    return None


_TEXT_FILE_CACHE = {}

def _parse_text_concept_file(file_path: str) -> Dict[str, Dict[str, str]]:
    """
    Parses a text file with ### Concept: structure into a dictionary.
    Returns: {concept_name_lower: {section_header_lower: content}}
    """
    global _TEXT_FILE_CACHE
    if file_path in _TEXT_FILE_CACHE:
        return _TEXT_FILE_CACHE[file_path]

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        concepts = {}
        # Split by "### Concept:"
        parts = re.split(r'### Concept:\s*', text, flags=re.IGNORECASE)
        
        for part in parts[1:]: # Skip the first part
            lines = part.split('\n')
            concept_name = lines[0].strip().lower()
            
            # Split by "#### " to get sections
            content_text = '\n'.join(lines[1:])
            section_parts = re.split(r'####\s*', content_text)
            
            sections = {}
            for section_part in section_parts:
                if not section_part.strip():
                    continue
                
                section_lines = section_part.split('\n')
                section_header = section_lines[0].strip().lower()
                section_content = '\n'.join(section_lines[1:]).strip()
                
                sections[section_header] = section_content
                
            concepts[concept_name] = sections
            
        _TEXT_FILE_CACHE[file_path] = concepts
        print(f"âœ… Parsed and cached text file: {file_path} ({len(concepts)} concepts)")
        return concepts
    except Exception as e:
        print(f"âŒ Error parsing text file {file_path}: {e}")
        return {}


def get_ground_truth_from_json(concept: str, section_name: str) -> str:
    """
    Retrieve ground truth content from JSON or Text file for a given concept and section.
    Uses cached mapping for fast lookup. No formatting - returns raw content for LLM consumption.
    
    Args:
        concept: The concept name to find
        section_name: The section/key within the concept to retrieve
    
    Returns:
        str: The relevant content from the file
    """
    try:        
        # ðŸ” GROUND TRUTH RETRIEVAL - INPUT ðŸ”
        print("=" * 70)
        print("ðŸ“š GROUND TRUTH RETRIEVAL - STARTED")
        print("=" * 70)
        print(f"ðŸŽ¯ CONCEPT: {concept}")
        print(f"ðŸ“‹ SECTION_NAME: {section_name}")
        print("=" * 70)
        
        # Get concept-to-file mapping
        mapping = _build_concept_to_file_mapping()
        concept_key = concept.lower().strip()
        
        print(f"âœ… Loaded hardcoded mapping for {len(mapping)} concepts")
        
        # Find the file for this concept
        file_path = mapping.get(concept_key)
        
        if not file_path:
            # Return empty string if concept not found in mapping
            print(f"âš ï¸ Concept '{concept}' not in mapping, returning empty string")
            print("=" * 70)
            return ""
        
        print(f"ðŸ“‚ Found concept in: {file_path}")
        
        # Handle Text files
        if file_path.endswith('.txt'):
            parsed_data = _parse_text_concept_file(file_path)
            
            if concept_key not in parsed_data:
                result = f"Concept '{concept}' not found in text file"
                print(f"âŒ {result}")
                print("=" * 70)
                return ""
            
            concept_sections = parsed_data[concept_key]
            
            # Use the hardcoded section key mapping
            section_key_mapping = _SECTION_KEY_MAPPING
            
            # Get mapped keys (try multiple possible keys)
            possible_keys = section_key_mapping.get(section_name.lower(), [section_name])
            if not isinstance(possible_keys, list):
                possible_keys = [possible_keys]
            
            # Try each possible key until we find content
            content = None
            used_key = None
            
            # Also try exact match with section_name
            keys_to_try = possible_keys + [section_name]
            
            for key in keys_to_try:
                key_lower = key.lower()
                if key_lower in concept_sections:
                    content = concept_sections[key_lower]
                    used_key = key
                    break
            
            if content is None:
                result = f"Section '{section_name}' not found for concept '{concept}' in text file"
            else:
                result = content
                
        # Handle JSON files
        else:
            # Load the JSON file
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract concept data using the concept name
            concept_data = _extract_concept_data_from_json(data, concept)
            
            if not concept_data:
                result = f"Concept '{concept}' not found in JSON data"
                print(f"âŒ {result}")
                print("=" * 70)
                return ""
            
            # Use the hardcoded section key mapping
            section_key_mapping = _SECTION_KEY_MAPPING
            
            # Get mapped keys (try multiple possible keys)
            possible_keys = section_key_mapping.get(section_name.lower(), [section_name])
            if not isinstance(possible_keys, list):
                possible_keys = [possible_keys]
            
            # Try each possible key until we find content
            content = None
            used_key = None
            for key in possible_keys:
                if key in concept_data:
                    content = concept_data[key]
                    used_key = key
                    break
            
            if content is None:
                result = f"Section '{section_name}' not found for concept '{concept}'"
            else:
                # Handle different data types but keep minimal processing
                if isinstance(content, list):
                    result = "\n".join([str(item) for item in content]) if content else ""
                elif isinstance(content, dict):
                    result = json.dumps(content, indent=2)  # Pretty print for better LLM parsing
                else:
                    result = str(content) if content else ""
        
        # ðŸ” GROUND TRUTH RETRIEVAL - OUTPUT ðŸ”
        print("ðŸ“š GROUND TRUTH RETRIEVAL - COMPLETED")
        print(f"ðŸ“‹ SECTION_KEY_USED: {used_key if 'used_key' in locals() else section_name}")
        print(f"ðŸ“ RESULT_LENGTH: {len(result)} characters")
        print(f"ðŸ“„ RESULT_PREVIEW: {result[:200]}...")
        print("=" * 70)
        
        return result
        
    except Exception as e:
        error_msg = f"Error retrieving ground truth for {concept} - {section_name}: Error: {e}, Used file: {file_path if 'file_path' in locals() else 'N/A'}"
        print(f"âŒ {error_msg}")
        print("=" * 70)
        # return result
        raise RuntimeError(error_msg) from e

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Simulation configuration helpers
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def create_simulation_config(variables: List, concept: str, action_config: Optional[Dict] = None) -> Dict:

    action_config = action_config or {}
    # Default parameters
    base_params = {"length": 1.0, "gravity": 9.8, "amplitude": 75, "mass": 1.0}
    
    # Extract independent variable that's being changed
    independent_var = None
    for var in variables:
        # Handle both Pydantic objects (legacy) and dictionaries (new format)
        if hasattr(var, 'role'):  # Pydantic object
            if var.role == "independent":
                independent_var = var.name.lower()
                break
        elif isinstance(var, dict):  # Dictionary format
            if var.get('role') == "independent":
                independent_var = var.get('name', '').lower()
                break
    
    if not independent_var:
        raise ValueError(f"No independent variable found for concept: {concept}")
    
    # Map concept variables to simulation parameters
    if "length" in independent_var or "length" in concept.lower():
        return {
            "concept": concept,
            "parameter_name": "length",
            "before_params": {**base_params, "length": 1.0},
            "after_params": {**base_params, "length": 3.0},
            "action_description": "increasing the pendulum length from 1.0m to 3.0m",
            "timing": {"before_duration": 8, "transition_duration": 3, "after_duration": 8},
            "agent_message": "Watch how the period changes as I increase the length for you...(Before Time Period was 2.01s and After Time Period is 3.47s)"
        }
    elif "gravity" in independent_var or "gravity" in concept.lower():
        return {
            "concept": concept,
            "parameter_name": "gravity",
            "before_params": {**base_params, "gravity": 9.8},
            "after_params": {**base_params, "gravity": 50.0},  # High gravity demonstration
            "action_description": "changing gravity from Earth (9.8 m/sÂ²) to high gravity (50 m/sÂ²)",
            "timing": {"before_duration": 8, "transition_duration": 3, "after_duration": 8},
            "agent_message": "Watch carefully as I change the gravity for you to see how the period changes...(Before Time Period was 2.01s and After Time Period is 0.89s)"
        }
    elif "amplitude" in independent_var or "angle" in independent_var:
        return {
            "concept": concept,
            "parameter_name": "amplitude",
            "before_params": {**base_params, "amplitude": 30},
            "after_params": {**base_params, "amplitude": 60},
            "action_description": "increasing the starting angle from 30Â° to 60Â°",
            "timing": {"before_duration": 6, "transition_duration": 2, "after_duration": 6},
            "agent_message": "Watch closely as I increase the swing angle for you to see how the period changes...(The time periods will remaain the same as 2.01 seconds before and after)"
        }
    elif "mass" in independent_var or "bob" in independent_var:
        # For pendulum physics, mass doesn't affect the period, but we can demonstrate this
        return {
            "concept": concept,
            "parameter_name": "mass_demo",
            "before_params": {**base_params, "mass": 1},
            "after_params": {**base_params, "mass": 10},  # Same parameters to show no change
            "action_description": "comparing pendulums with different bob masses (but same period)",
            "timing": {"before_duration": 8, "transition_duration": 3, "after_duration": 8},
            "agent_message": "Watch this carefully! I'll show you how changing the bob mass affects the period - this might surprise you!(The time periods will remain the same as 2.01 seconds before and after)"
        }
    elif "frequency" in independent_var or "period" in independent_var:
        # Demonstrate period/frequency by changing length
        return {
            "concept": concept,
            "parameter_name": "length",
            "before_params": {**base_params, "length": 0.5},
            "after_params": {**base_params, "length": 2.0},
            "action_description": "changing length to show how period and frequency are related",
            "timing": {"before_duration": 7, "transition_duration": 3, "after_duration": 7},
            "agent_message": "I'll show you how changing length affects both period and frequency - watch this demonstration..."
        }
    else:
        raise ValueError(f"Unrecognized independent variable '{independent_var}' for concept: {concept}")


def select_most_relevant_image_for_concept_introduction(concept: str, definition_context: str, language: str = "English", model: str = "gemma-4-31b-it") -> Optional[Dict]:
    """
    Select the most pedagogically relevant image for introducing a concept.
    Uses the concept-to-file mapping to find the correct JSON file.
    Filters images by language before selection.
    
    Args:
        concept: The concept name (can be in any case)
        definition_context: The context/definition being provided to the student
        language: Language for image selection ("English" or "Kannada"). Defaults to "English".
        model: Model to use for image selection. Defaults to gemma-4-31b-it.
    
    Returns:
        Dict with url, description, and relevance_reason, or None if no images found
    """
    try:
        # Get concept-to-file mapping
        mapping = _build_concept_to_file_mapping()
        concept_key = concept.lower().strip()
        
        # Find the JSON file for this concept
        json_file_path = mapping.get(concept_key)
        
        if not json_file_path:
            print(f"âš ï¸ Concept '{concept}' not in mapping, cannot retrieve images")
            return None
        
        print(f"ðŸ“‚ Looking for images in: {json_file_path}")
        
        # Load the JSON file
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Extract concept data
        concept_data = _extract_concept_data_from_json(data, concept)
        
        if not concept_data:
            print(f"Concept '{concept}' not found in JSON data")
            return None
        
        # Get images from concept data (handle different key variations)
        # 8.json and NCERT Class 7.json use "images" (plural)
        # 11.json and 12.json use "image" (singular)
        all_images = concept_data.get("images", concept_data.get("image", concept_data.get("Images", [])))
        
        if not all_images:
            print(f"No images found for concept '{concept}'")
            return None
        
        # Filter images by language
        available_images = [
            img for img in all_images 
            if img.get("language", "").lower() == language.lower()
        ]
        
        # Fallback: if no images match the language, use all images
        if not available_images:
            print(f"âš ï¸ No images found for language '{language}', using all available images")
            available_images = all_images
        else:
            print(f"âœ… Found {len(available_images)} image(s) for language '{language}'")
        
        if not available_images:
            print(f"No images available after language filtering")
            return None
        
        # Create LLM prompt for image selection
        images_text = "\n".join([
            f"Image {i+1}: {img.get('description', 'No description')}" 
            for i, img in enumerate(available_images)
        ])
        
        selection_prompt = f"""You are helping select the most pedagogically effective image for introducing the concept "{concept}" to a Class 7 student.

Context being provided to student:
{definition_context}

Available images:
{images_text}

Select the image that would be MOST helpful for a 12-13 year old student to understand this concept during the definition phase.

Consider:
- Visual clarity and simplicity
- Direct relevance to the core concept
- Age-appropriate complexity
- Ability to reinforce the definition

Respond with JSON only:
{{
    "selected_image_number": <1-based index>,
    "relevance_reason": "<2-3 sentences explaining why this image is best for concept introduction>"
}}"""
        
        # Get LLM response with fallback
        response = invoke_llm_with_fallback(
            [HumanMessage(content=selection_prompt)],
            operation_name="Image selection",
        )
        
        # Parse response
        json_text = extract_json_block(response.content)
        selection_data = json.loads(json_text)
        
        selected_index = selection_data.get("selected_image_number", 1) - 1  # Convert to 0-based
        
        if 0 <= selected_index < len(available_images):
            selected_image = available_images[selected_index]
            return {
                "url": selected_image.get("url", ""),
                "description": selected_image.get("description", ""),
                "relevance_reason": selection_data.get("relevance_reason", "This image was selected as most relevant for concept introduction.")
            }
        else:
            print(f"Invalid image selection index: {selected_index}")
            return None
            
    except (MinuteLimitExhaustedError, DayLimitExhaustedError):
        raise
    except Exception as e:
        print(f"Error selecting image for concept '{concept}': {e}")
        import traceback
        traceback.print_exc()
        return None


# â”€â”€â”€ Memory Optimization Functions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def identify_node_segments_from_transitions(messages: list, transitions: list) -> list:
    """
    Split messages into segments based on recorded node transitions.
    Transition happens AFTER the agent response, so messages belong to the 'from_node'.
    """
    if not transitions:
        # No transitions recorded, treat all messages as one segment  
        return [{"node": "unknown", "messages": messages, "start_idx": 0, "end_idx": len(messages)}]
    
    segments = []
    start_idx = 0
    
    for transition in transitions:
        # Messages up to (and including) transition point belong to 'from_node'
        end_idx = transition["transition_after_message_index"] 
        
        if end_idx > start_idx:
            segments.append({
                "node": transition["from_node"],
                "messages": messages[start_idx:end_idx],
                "start_idx": start_idx,
                "end_idx": end_idx
            })
        start_idx = end_idx
    
    # Add the final segment (current node messages) - messages after last transition
    if start_idx < len(messages):
        current_node = transitions[-1]["to_node"] if transitions else "current"
        segments.append({
            "node": current_node,
            "messages": messages[start_idx:], 
            "start_idx": start_idx,
            "end_idx": len(messages)
        })
    
    return segments

def create_educational_summary(messages: list, model: str = "gemma-4-31b-it") -> str:
    """
    Use LLM to create a proper educational summary of the conversation.
    
    Args:
        messages: List of conversation messages
        model: Model to use for summarization. Defaults to gemma-4-31b-it.
    """
    if not messages:
        return ""
    
    # Extract agent messages for summarization
    agent_messages = [msg.content for msg in messages if isinstance(msg, AIMessage)]
    student_messages = [msg.content for msg in messages if isinstance(msg, HumanMessage)]
    
    if not agent_messages:
        return f"Student made {len(student_messages)} responses"
    
    # Build conversation text for summarization
    conversation_text = ""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            conversation_text += f"Student: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            conversation_text += f"Agent: {msg.content}\n"
    
    # Limit conversation text to avoid token overflow
    if len(conversation_text) > 2000:
        conversation_text = conversation_text[:2000] + "..."
    
    # Use LLM to summarize
    summary_prompt = f"""Summarize the following educational conversation in 2-3 sentences, focusing on:
- What concept was being taught
- Student's understanding level
- Key pedagogical interactions

Conversation:
{conversation_text}

Summary:"""
    
    
    try:
        summary_response = invoke_llm_with_fallback(
            [HumanMessage(content=summary_prompt)],
            operation_name="Educational summary",
        )
        return summary_response.content.strip()
    except Exception as e:
        print(f"âŒ Error creating LLM summary: {e}")
        # Fallback to simple summary if LLM fails
        raise e
        return f"Educational discussion with {len(messages)} exchanges about the concept"

def create_educational_summary_from_text(conversation_text: str, model: str = "gemma-4-31b-it") -> str:
    """
    Create an LLM-generated summary from conversation text.
    
    Args:
        conversation_text: Text of the conversation to summarize
        model: Model to use for summarization. Defaults to gemma-4-31b-it.
    """
    try:
        if not conversation_text.strip():
            return "Empty conversation segment"
        
        # Limit conversation text to avoid token overflow
        if len(conversation_text) > 2000:
            conversation_text = conversation_text[:2000] + "..."
        
        # Create educational summary prompt
        summary_prompt = f"""Summarize the following educational conversation in 2-3 sentences, focusing on:
- What concept was being taught
- Student's understanding level  
- Key pedagogical interactions

Conversation:
{conversation_text}

Summary:"""

        summary_response = invoke_llm_with_fallback(
            [HumanMessage(content=summary_prompt)],
            operation_name="Summary from text",
        )
        return summary_response.content.strip()
    except Exception as e:
        print(f"âŒ Error creating LLM summary: {e}")
        # Fallback to simple summary if LLM fails
        raise e
        return "Educational discussion about the concept"

def build_node_aware_conversation_history(state: AgentState, current_node: str) -> str:
    """
    Keep exact messages from current and previous node interactions.
    Use cached summaries and only summarize new content incrementally.
    """
    messages = state.get("messages", [])
    transitions = state.get("node_transitions", [])
    model = state.get("model", "gemma-4-31b-it")
    
    # For short conversations, use full history
    if len(messages) <= 6:
        return build_conversation_history(state)
    
    # Get node segments based on recorded transitions
    segments = identify_node_segments_from_transitions(messages, transitions)
    
    print(f"ðŸ“Š MEMORY OPTIMIZATION: Found {len(segments)} node segments")
    
    if len(segments) >= 2:
        # Keep current + previous node segments exact
        current_segment = segments[-1]  # Current node
        previous_segment = segments[-2]  # Previous node
        older_segments = segments[:-2]   # Everything before previous node
        
        print(f"ðŸ“Š Current node: {current_segment['node']} ({len(current_segment['messages'])} messages)")
        print(f"ðŸ“Š Previous node: {previous_segment['node']} ({len(previous_segment['messages'])} messages)")
        print(f"ðŸ“Š Older segments: {len(older_segments)} segments")
        
        # Handle summary efficiently
        summary = ""
        
        if older_segments:
            # Calculate what needs to be summarized
            older_messages = []
            for segment in older_segments:
                older_messages.extend(segment["messages"])
            
            # Get last older index directly from segment metadata (O(1) operation)
            last_older_index = older_segments[-1]["end_idx"] - 1 if older_segments else -1
            
            # Check if we need to update summary
            if last_older_index <= state.get("summary_last_index", -1):
                # Use existing summary - no new messages to summarize
                summary = state.get("summary", "")
                print(f"ðŸ“Š âœ… Using existing summary (covers up to index {state.get('summary_last_index', -1)})")
            else:
                # Need to update summary with new messages
                new_messages_start = state.get("summary_last_index", 0) + 1
                new_messages = messages[new_messages_start:last_older_index + 1]

                if state.get("summary", ""):
                    # Combine old summary with new messages
                    print(f"Old Summary: {state.get('summary')}")
                    combined_content = f"Previous summary: {state.get('summary')}\n\nNew messages:\n"
                    for msg in new_messages:
                        if isinstance(msg, HumanMessage):
                            combined_content += f"Student: {msg.content}\n"
                        elif isinstance(msg, AIMessage):
                            combined_content += f"Agent: {msg.content}\n"
                    
                    print(f"ðŸ“Š ðŸ”„ Updating summary: old summary + {len(new_messages)} new messages...")
                    summary = create_educational_summary_from_text(combined_content, model=model)
                else:
                    # First time - just summarize the messages
                    print(f"ðŸ“Š ðŸ”„ Creating first summary for {len(new_messages)} messages...")
                    summary = create_educational_summary(new_messages, model=model)
                
                # Update summary state
                state["summary"] = summary
                state["summary_last_index"] = last_older_index
                print(f"ðŸ“Š ðŸ’¾ Updated summary (now covers up to index {last_older_index})")
            
            summary = f"Previous conversation summary: {summary}\n\n"
        
        # Format recent messages (previous + current node) exactly
        recent_messages = previous_segment["messages"] + current_segment["messages"]
        recent_text = ""
        for msg in recent_messages:
            if isinstance(msg, HumanMessage):
                recent_text += f"Student: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                recent_text += f"Agent: {msg.content}\n"
        
        optimized_history = summary + recent_text.strip()
        print(f"ðŸ“Š OPTIMIZATION RESULT: {len(build_conversation_history(state))} -> {len(optimized_history)} chars")
        return optimized_history
    
    else:
        # Not enough transitions, fall back to regular history
        print(f"ðŸ“Š Not enough transitions, using full history")
        return build_conversation_history(state)

def reset_memory_summary(state: AgentState):
    """
    Reset the memory summary. Useful for testing or manual management.
    """
    if "summary" in state:
        del state["summary"]
        del state["summary_last_index"]
        print("ðŸ“Š ðŸ—‘ï¸ Memory summary reset")

# â”€â”€â”€ Pedagogicalâ€move context (shared between traditional and simulation nodes) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


# ============================================================================
# Math Agent Utilities
# (Used by educational_agent_math_tutor â€” problem loading, message building)
# ============================================================================

def load_problem_from_json(problem_id: str, problems_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Load a problem definition from JSON files.

    Searches all JSON files in the problems_json directory for the specified problem_id.

    Args:
        problem_id: Unique identifier for the problem (e.g., "add_frac_same_den_01")
        problems_dir: Directory containing problem JSON files. Defaults to the
            math tutor config value, currently math_problems_jsons.

    Returns:
        Dictionary containing problem data

    Raises:
        FileNotFoundError: If problems_dir doesn't exist
        ValueError: If problem_id not found in any JSON file
    """
    current_dir = str(PROJECT_ROOT)
    if problems_dir is None:
        try:
            from educational_agent_math_tutor.config import PROBLEMS_DIR
            problems_dir = PROBLEMS_DIR
        except Exception:
            problems_dir = "math_problems_jsons"

    candidate_dirs = [problems_dir]
    if problems_dir != "math_problems_jsons":
        candidate_dirs.append("math_problems_jsons")
    if problems_dir != "problems_json":
        candidate_dirs.append("problems_json")

    problems_path = None
    for candidate_dir in candidate_dirs:
        candidate_path = os.path.join(current_dir, candidate_dir)
        if os.path.exists(candidate_path):
            problems_path = candidate_path
            break

    if problems_path is None:
        searched = ", ".join(os.path.join(current_dir, d) for d in candidate_dirs)
        raise FileNotFoundError(f"Problems directory not found. Searched: {searched}")

    for filename in os.listdir(problems_path):
        if not filename.endswith('.json'):
            continue

        filepath = os.path.join(problems_path, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()

                json_objects = []
                current_obj = ""
                brace_count = 0

                for char in content:
                    current_obj += char
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0 and current_obj.strip(' \n\r\t,[]'):
                            try:
                                obj = json.loads(current_obj.strip(' \n\r\t,[]'))
                                json_objects.append(obj)
                            except json.JSONDecodeError:
                                pass
                            current_obj = ""

                for problem_data in json_objects:
                    if problem_data.get('problem_id') == problem_id:
                        print(f"âœ… Loaded problem '{problem_id}' from {filename}")
                        print(f"ðŸ“š Problem data: {problem_data}")
                        return problem_data

        except Exception as e:
            print(f"âš ï¸ Error reading {filename}: {e}")
            continue

    raise ValueError(f"Problem ID '{problem_id}' not found in {problems_path}")


def get_step_descriptions(steps: List[Dict[str, Any]]) -> List[str]:
    """Extract step descriptions from canonical solution steps."""
    return [step['description'] for step in steps]


def format_required_concepts(concepts: List[str]) -> str:
    """Format required concepts list as a readable string."""
    if not concepts:
        return "None specified"
    return ", ".join(concepts)


def build_messages_with_history(
    state: Dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    format_instructions: Optional[str] = None,
    remove_problem_messages: bool = False,
    include_last_message: bool = False,
) -> List:
    """
    Build a single-message list for LLM invocation using the reference pattern.

    Everything â€” system prompt, conversation history, last student message
    (optional), task prompt, and format instructions â€” is assembled into ONE
    plain-text string and wrapped in a single HumanMessage.

    Assembled string order:
        {system_prompt + language instruction}

        Conversation History:
        Student: ...
        Agent:   ...

        Student's Latest Response: {last_user_msg}   â† only if include_last_message=True

        {user_prompt}

        {format_instructions}    â† appended last, maximum recency weight

    Args:
        state: Agent state containing messages
        system_prompt: Core system instruction (tutor persona, node task, etc.)
        user_prompt: Task context / question for this turn
        format_instructions: Pydantic format instructions (appended at end)
        remove_problem_messages: Kept for backward-compatibility; no effect in
            the text-serialisation pattern.
        include_last_message: If True and state["last_user_msg"] is set, appends
            the student's latest response explicitly.

    Returns:
        [HumanMessage(combined_prompt_string)]  â€” single-element list compatible
        with invoke_llm_with_fallback()
    """
    # Append language instruction to system prompt
    if state.get("is_kannada", False):
        system_prompt += "\n\nIMPORTANT: You must respond ONLY in Kannada language. All your responses must be in Kannada script, not English."
    else:
        system_prompt += "\n\nIMPORTANT: You must respond ONLY in English. All your responses must be in English, not Kannada or any other language."

    # Build conversation history as labelled text
    history = build_conversation_history(state)

    # Assemble prompt parts using a PromptTemplate
    template_parts = ["{system_prompt}"]
    template_vars = ["system_prompt"]

    # Add history if available
    if history:
        template_parts.append("\n\nConversation History:\n{history}")
        template_vars.append("history")

    # Add last user message if requested
    if include_last_message and state.get("last_user_msg"):
        template_parts.append("\n\nStudent's Latest Response: {last_user_message}")
        template_vars.append("last_user_message")

    # Add the task prompt
    template_parts.append("\n\n{user_prompt}")
    template_vars.append("user_prompt")

    # Add output contract and format instructions at the end for maximum recency weight.
    if format_instructions:
        template_parts.append(
            "\n\nIMPORTANT OUTPUT CONTRACT:\n"
            "- Return ONLY a valid JSON object.\n"
            "- Do NOT include markdown code fences.\n"
            "- Do NOT include any extra prose before or after JSON."
        )
        template_parts.append("\n\n{format_instructions}")
        template_vars.append("format_instructions")

    template_string = "".join(template_parts)
    prompt_template = PromptTemplate(
        input_variables=template_vars,
        template=template_string,
    )

    template_values: Dict[str, str] = {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
    }
    if history:
        template_values["history"] = history
    if include_last_message and state.get("last_user_msg"):
        template_values["last_user_message"] = state["last_user_msg"]
    if format_instructions:
        template_values["format_instructions"] = format_instructions

    final_prompt = prompt_template.format(**template_values)

    n_history = len(state.get("messages", []))
    print(
        f"ðŸ“Š Built prompt: system + {n_history} history msg(s) + task prompt"
        + (" + last_user_msg" if include_last_message and state.get("last_user_msg") else "")
        + (" + format spec" if format_instructions else "")
    )
    print(f"ðŸ“ Prompt length: {len(final_prompt)} characters")

    return [HumanMessage(content=final_prompt)]










