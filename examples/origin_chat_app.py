"""Simple Tkinter desktop chat for testing a saved ORIGIN checkpoint.

Run: python -m examples.origin_chat_app
No external AI service or third-party GUI package is used.
"""
from __future__ import annotations

import argparse
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from src.origin import ConversationSession, TransformerLanguageModel


class OriginChatApp:
    def __init__(self, root: tk.Tk, checkpoint: str | None = None) -> None:
        self.root = root
        self.root.title("ORIGIN - お試しチャット")
        self.root.geometry("760x620")
        self.root.minsize(520, 420)
        self.session = None
        self.busy = False
        self.results: queue.Queue = queue.Queue()

        header = ttk.Frame(root, padding=10)
        header.pack(fill=tk.X)
        ttk.Label(header, text="ORIGIN", font=("Segoe UI", 18, "bold")).pack(side=tk.LEFT)
        self.model_label = ttk.Label(header, text="モデル未読み込み")
        self.model_label.pack(side=tk.LEFT, padx=14)
        ttk.Button(header, text="モデルを開く", command=self.choose_checkpoint).pack(side=tk.RIGHT)

        self.chat = scrolledtext.ScrolledText(root, wrap=tk.WORD, state=tk.DISABLED,
                                              font=("Yu Gothic UI", 11), padx=12, pady=10)
        self.chat.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))
        self.chat.tag_configure("user", foreground="#1677cc", spacing1=8, spacing3=8)
        self.chat.tag_configure("assistant", foreground="#16834a", spacing1=8, spacing3=8)
        self.chat.tag_configure("system", foreground="#777777")

        controls = ttk.Frame(root, padding=(10, 4))
        controls.pack(fill=tk.X)
        self.message = tk.Text(controls, height=3, wrap=tk.WORD, font=("Yu Gothic UI", 11))
        self.message.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.message.bind("<Control-Return>", self._send_shortcut)
        self.send_button = ttk.Button(controls, text="送信", command=self.send)
        self.send_button.pack(side=tk.LEFT, padx=(8, 0), fill=tk.Y)
        footer = ttk.Frame(root, padding=(10, 0, 10, 8))
        footer.pack(fill=tk.X)
        self.status = tk.StringVar(value="チェックポイントを読み込んでください。")
        ttk.Label(footer, textvariable=self.status).pack(side=tk.LEFT)
        ttk.Button(footer, text="会話をリセット", command=self.clear).pack(side=tk.RIGHT)

        self._append("system", "ORIGINの実験用チャットです。外部AIは使用しません。\n"
                              "学習が不十分な場合、返答は意味不明になることがあります。")
        if checkpoint:
            self.load_checkpoint(checkpoint)
        self.root.after(100, self._poll_results)

    def _append(self, role: str, content: str) -> None:
        self.chat.configure(state=tk.NORMAL)
        label = {"user": "あなた", "assistant": "ORIGIN", "system": "案内"}[role]
        self.chat.insert(tk.END, f"{label}\n{content}\n\n", role)
        self.chat.configure(state=tk.DISABLED)
        self.chat.see(tk.END)

    def choose_checkpoint(self) -> None:
        path = filedialog.askopenfilename(
            title="ORIGINチェックポイントを選択",
            filetypes=[("ORIGIN checkpoint", "*.json"), ("JSON", "*.json"), ("All files", "*.*")],
        )
        if path:
            self.load_checkpoint(path)

    def load_checkpoint(self, path: str) -> None:
        try:
            model, tokenizer = TransformerLanguageModel.load_checkpoint(path)
            history = Path("data") / "origin_chat_history.json"
            self.session = ConversationSession(model, tokenizer, history, max_history_turns=100)
            self.model_label.configure(text=f"読み込み済み: {Path(path).name}")
            self.status.set(f"準備完了 / context {model.context_size} / vocab {model.vocabulary_size}")
            self._append("system", f"モデルを読み込みました: {path}")
            for turn in self.session.export_history():
                self._append(turn["role"], turn["content"])
        except Exception as error:
            messagebox.showerror("読み込みエラー", str(error))
            self.status.set("モデルを読み込めませんでした。")

    def _send_shortcut(self, _event):
        self.send()
        return "break"

    def send(self) -> None:
        text = self.message.get("1.0", tk.END).strip()
        if not text or self.busy:
            return
        if self.session is None:
            messagebox.showinfo("モデル未読み込み", "先にチェックポイントを読み込んでください。")
            return
        self.message.delete("1.0", tk.END)
        self._append("user", text)
        self.busy = True
        self.send_button.configure(state=tk.DISABLED)
        self.status.set("ORIGINが返答を生成しています…")
        session = self.session

        def generate():
            try:
                result = session.reply(text, max_new_tokens=100, temperature=0.7, top_k=20)
                self.results.put(("ok", result["answer"]))
            except Exception as error:
                self.results.put(("error", str(error)))

        threading.Thread(target=generate, daemon=True).start()

    def _poll_results(self) -> None:
        try:
            while True:
                status, payload = self.results.get_nowait()
                self.busy = False
                self.send_button.configure(state=tk.NORMAL)
                if status == "ok":
                    self._append("assistant", payload)
                    self.status.set("返答を生成しました。")
                else:
                    self._append("system", "生成エラー: " + payload)
                    self.status.set("生成に失敗しました。")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_results)

    def clear(self) -> None:
        if self.busy:
            return
        if self.session is not None:
            self.session.clear()
        self.chat.configure(state=tk.NORMAL)
        self.chat.delete("1.0", tk.END)
        self.chat.configure(state=tk.DISABLED)
        self._append("system", "会話履歴をリセットしました。")

def main() -> None:
    parser = argparse.ArgumentParser(description="ORIGIN simple desktop chat")
    parser.add_argument("--checkpoint", help="path to an ORIGIN checkpoint JSON")
    args = parser.parse_args()
    root = tk.Tk()
    OriginChatApp(root, args.checkpoint)
    root.mainloop()


if __name__ == "__main__":
    main()
