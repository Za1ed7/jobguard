from __future__ import annotations

from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .language import detect_language
from .prediction import load_bundle, predict_text
from .translation import translate_to_english


class JobGuardApp:
    def __init__(self, root: tk.Tk, model_path: str | Path = "artifacts/jobguard_model.joblib"):
        self.root = root
        self.model_path = model_path
        self.bundle = None
        self.selected_file = tk.StringVar()
        self.status = tk.StringVar(value="Select an English job-posting text file to begin.")
        self._build_ui()
        try:
            self.bundle = load_bundle(model_path)
            self.status.set("Model loaded. Select a vacancy text file.")
        except Exception as exc:
            self.status.set(f"Model is not ready: {exc}")

    def _build_ui(self) -> None:
        self.root.title("JobGuard — Job Posting Risk Review")
        self.root.geometry("900x720")
        self.root.minsize(720, 560)

        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="JobGuard", font=("Segoe UI", 22, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="Machine-learning screening for suspicious job postings",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(0, 16))

        file_row = ttk.Frame(outer)
        file_row.pack(fill="x", pady=(0, 10))
        ttk.Entry(file_row, textvariable=self.selected_file).pack(side="left", fill="x", expand=True)
        ttk.Button(file_row, text="Browse…", command=self._browse).pack(side="left", padx=(8, 0))
        self.analyze_button = ttk.Button(outer, text="Analyze vacancy", command=self._analyze)
        self.analyze_button.pack(anchor="w", pady=(0, 10))
        ttk.Label(outer, textvariable=self.status, wraplength=840).pack(anchor="w", pady=(0, 8))

        ttk.Label(outer, text="Analysis result", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.result = tk.Text(outer, height=22, wrap="word", font=("Consolas", 10))
        self.result.pack(fill="both", expand=True, pady=(6, 8))
        self.result.tag_configure("risk", foreground="#a61b1b", font=("Consolas", 10, "bold"))
        self.result.tag_configure("caution", foreground="#815500", font=("Consolas", 10, "bold"))
        self.result.insert("end", "JobGuard is a screening aid, not proof that a vacancy is safe or fraudulent.\n")
        self.result.configure(state="disabled")

        ttk.Label(
            outer,
            text="Privacy: English text is processed locally. Russian translation requires consent and sends text to an external provider.",
            wraplength=840,
        ).pack(anchor="w")

    def _browse(self) -> None:
        filename = filedialog.askopenfilename(
            title="Select a vacancy text file",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if filename:
            self.selected_file.set(filename)

    def _analyze(self) -> None:
        if self.bundle is None:
            messagebox.showerror("Model unavailable", "Train a model first. See the README for instructions.")
            return
        path = Path(self.selected_file.get())
        if not path.is_file():
            messagebox.showwarning("Select a file", "Choose an existing UTF-8 text file first.")
            return
        try:
            if path.stat().st_size > 1_000_000:
                raise ValueError("The selected file is larger than 1 MB. Please use a smaller text file.")
            text = path.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError, ValueError) as exc:
            messagebox.showerror("File error", str(exc))
            return
        if not text:
            messagebox.showwarning("Empty file", "The selected file contains no text.")
            return

        language = detect_language(text)
        translate = False
        if language in {"ru", "mixed"}:
            translate = messagebox.askyesno(
                "External translation consent",
                "This model is trained primarily on English job postings.\n\n"
                "To analyze this text, JobGuard can send it to Google Translate through an external service.\n\n"
                "Do you consent to sending the full vacancy text for translation?",
            )
            if not translate:
                self.status.set("Not analyzed. No text was sent to an external translation service.")
                return
        elif language == "unknown":
            messagebox.showwarning("Unsupported text", "The file does not contain recognizable English or Russian text.")
            return

        self.analyze_button.configure(state="disabled")
        self.status.set("Analyzing…")
        threading.Thread(target=self._worker, args=(text, language, translate), daemon=True).start()

    def _worker(self, original: str, language: str, translate: bool) -> None:
        try:
            analyzed_text = translate_to_english(original) if translate else original
            result = predict_text(analyzed_text, self.bundle)
            self.root.after(0, self._show_result, original, analyzed_text, language, result, None)
        except Exception as exc:
            self.root.after(0, self._show_result, original, original, language, None, str(exc))

    def _show_result(self, original, analyzed_text, language, result, error) -> None:
        self.analyze_button.configure(state="normal")
        self.result.configure(state="normal")
        self.result.delete("1.0", "end")
        if error:
            self.status.set("Analysis failed.")
            self.result.insert("end", f"Error: {error}\n")
            self.result.configure(state="disabled")
            return

        self.status.set("Analysis complete. Review the warning below.")
        self.result.insert("end", f"Detected language: {language}\n\n")
        self.result.insert("end", "Original vacancy text:\n")
        self.result.insert("end", original[:3000] + ("…" if len(original) > 3000 else "") + "\n\n")
        if analyzed_text != original:
            self.result.insert("end", "Translated text used for analysis:\n")
            self.result.insert("end", analyzed_text[:3000] + ("…" if len(analyzed_text) > 3000 else "") + "\n\n")
        self.result.insert("end", f"Screening result: {result['verdict']}\n", "risk" if result["label"] == 1 else "caution")
        self.result.insert("end", f"Model fraud-risk score: {result['fraud_score'] * 100:.1f}%\n")
        self.result.insert("end", f"Model legitimate-class score: {result['legitimate_score'] * 100:.1f}%\n\n")
        self.result.insert(
            "end",
            "These scores are model outputs, not calibrated real-world probabilities. "
            "A low score does not establish that the employer is genuine. Verify independently.\n",
        )
        self.result.configure(state="disabled")


def main() -> None:
    root = tk.Tk()
    JobGuardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
