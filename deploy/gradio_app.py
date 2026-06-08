"""
Gradio UI — HuggingFace Spaces pe free deploy hoga.
https://huggingface.co/spaces pe "New Space" → Gradio → ye file upload karo.

Local run:
    pip install gradio
    python deploy/gradio_app.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
from dotenv import load_dotenv

load_dotenv()


def build_agent():
    provider = os.getenv("LLM_PROVIDER", "groq")
    model = os.getenv("MODEL_NAME", None)

    from agent.agent import Agent
    return Agent(provider=provider, model=model, enable_vector_memory=False)


agent = build_agent()


def respond(message: str, history: list, system_prompt: str,
            temperature: float, max_tokens: int):
    """Gradio chat function"""
    if not message.strip():
        return "", history

    # System prompt change hone pe agent reset karo
    if system_prompt != agent.memory.system_prompt:
        agent.memory.system_prompt = system_prompt
        agent.memory.clear()

    try:
        response = agent.chat(message, verbose=False)
    except Exception as e:
        response = f"Error: {e}"

    history.append([message, response])
    return "", history


def clear_memory():
    agent.memory.clear()
    return [], "Memory cleared."


with gr.Blocks(theme=gr.themes.Soft(), title="AI Agent") as demo:
    gr.Markdown("# 🤖 AI Agent\nPowered by LLaMA 3 via Groq (free)")

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=500, label="Conversation")
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Type your message...",
                    show_label=False,
                    scale=4,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)

        with gr.Column(scale=1):
            gr.Markdown("### Settings")
            system_prompt = gr.Textbox(
                value="You are a helpful AI assistant with access to tools. Be concise and accurate.",
                label="System Prompt",
                lines=4,
            )
            temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.1, label="Temperature")
            max_tokens = gr.Slider(64, 2048, value=512, step=64, label="Max Tokens")
            clear_btn = gr.Button("Clear Memory", variant="secondary")
            status_box = gr.Textbox(label="Status", interactive=False)

    send_btn.click(
        respond,
        inputs=[msg_input, chatbot, system_prompt, temperature, max_tokens],
        outputs=[msg_input, chatbot],
    )
    msg_input.submit(
        respond,
        inputs=[msg_input, chatbot, system_prompt, temperature, max_tokens],
        outputs=[msg_input, chatbot],
    )
    clear_btn.click(clear_memory, outputs=[chatbot, status_box])


if __name__ == "__main__":
    demo.launch(
        server_port=7860,
        share=False,        # True karo to public URL milega
        show_error=True,
    )
