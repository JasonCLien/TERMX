from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from app.common.vector_index import TermSearcher


BG = "#0d0d0d"
FG = "#e0e0e0"
WIDGET_BG = "#141414"
PANEL_BG = "#101010"
ACCENT = "#7eb8f8"
MUTED = "#6f6f6f"
DIV_LINE = "#2a2a2a"
ERR = "#ff8a80"


class QueryApp:
    def __init__(self, data_dir: str = "data"):
        self.root = tk.Tk()
        self.root.title("TERMX")
        self.root.geometry("980x660")
        self.root.minsize(760, 480)
        self.root.configure(bg=BG)

        self.data_dir = Path(data_dir)
        self.searcher: TermSearcher | None = None
        self.queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.loading = False
        self.request_id = 0
        self.active_request_id: int | None = None
        self.pending_search: tuple[int, str, int, bool, bool] | None = None
        self.results_by_item: dict[str, dict] = {}
        self.use_rewrite = tk.BooleanVar(value=True)
        self.use_llm = tk.BooleanVar(value=False)

        self._setup_style()
        self._build_ui()
        self.root.after(100, self._poll_queue)
        self._load_searcher_async()

    def _setup_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TLabel", background=BG, foreground=FG, font=("Microsoft YaHei", 9))
        style.configure("TButton", background="#1f1f1f", foreground=FG, borderwidth=0, padding=(12, 6))
        style.map("TButton", background=[("active", "#2a2a2a")])
        style.configure("TSpinbox", fieldbackground=WIDGET_BG, foreground=FG, background=WIDGET_BG)
        style.configure(
            "Treeview",
            background=PANEL_BG,
            foreground=FG,
            fieldbackground=PANEL_BG,
            borderwidth=0,
            rowheight=30,
            font=("Microsoft YaHei", 9),
        )
        style.configure(
            "Treeview.Heading",
            background="#181818",
            foreground=ACCENT,
            relief="flat",
            font=("Microsoft YaHei", 9, "bold"),
        )
        style.map("Treeview", background=[("selected", "#243447")], foreground=[("selected", FG)])

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=16, pady=(14, 8))
        tk.Label(header, text="TERMX", bg=BG, fg=ACCENT, font=("Microsoft YaHei", 16, "bold")).pack(side="left")
        tk.Label(header, text="中文术语 -> 英文论文术语", bg=BG, fg=MUTED, font=("Microsoft YaHei", 9)).pack(side="left", padx=(12, 0))

        search_bar = tk.Frame(self.root, bg=BG)
        search_bar.pack(fill="x", padx=16, pady=(0, 10))
        search_bar.columnconfigure(0, weight=1)

        self.query_entry = tk.Entry(
            search_bar,
            font=("Microsoft YaHei", 12),
            bg=WIDGET_BG,
            fg=FG,
            insertbackground=FG,
            relief="flat",
            highlightthickness=1,
            highlightbackground="#252525",
            highlightcolor=ACCENT,
        )
        self.query_entry.grid(row=0, column=0, sticky="ew", ipady=9)
        self.query_entry.bind("<Return>", lambda _e: self._do_search())

        tk.Label(search_bar, text="Top K", bg=BG, fg=MUTED).grid(row=0, column=1, padx=(12, 4))
        self.top_k = tk.IntVar(value=8)
        self.top_spin = ttk.Spinbox(search_bar, from_=1, to=30, textvariable=self.top_k, width=4)
        self.top_spin.grid(row=0, column=2)
        self.rewrite_check = tk.Checkbutton(
            search_bar,
            text="Qwen改写",
            variable=self.use_rewrite,
            bg=BG,
            fg=FG,
            selectcolor=WIDGET_BG,
            activebackground=BG,
            activeforeground=ACCENT,
            font=("Microsoft YaHei", 9),
            relief="flat",
        )
        self.rewrite_check.grid(row=0, column=3, padx=(10, 0))
        self.llm_check = tk.Checkbutton(
            search_bar,
            text="Qwen精排",
            variable=self.use_llm,
            bg=BG,
            fg=FG,
            selectcolor=WIDGET_BG,
            activebackground=BG,
            activeforeground=ACCENT,
            font=("Microsoft YaHei", 9),
            relief="flat",
        )
        self.llm_check.grid(row=0, column=4, padx=(10, 0))
        ttk.Button(search_bar, text="查询", command=self._do_search).grid(row=0, column=5, padx=(10, 0))

        tk.Frame(self.root, height=1, bg=DIV_LINE).pack(fill="x", padx=16)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=10)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=0)
        body.columnconfigure(2, weight=2)
        body.rowconfigure(0, weight=1)

        columns = ("rank", "term", "score", "freq", "docs", "zh")
        self.tree = ttk.Treeview(body, columns=columns, show="headings", selectmode="browse")
        for col, text, width, anchor in [
            ("rank", "#", 42, "center"),
            ("term", "英文术语", 230, "w"),
            ("score", "分数", 70, "e"),
            ("freq", "频次", 70, "e"),
            ("docs", "文档", 70, "e"),
            ("zh", "中文提示", 120, "w"),
        ]:
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor=anchor, stretch=(col == "term"))
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        tk.Frame(body, width=1, bg=DIV_LINE).grid(row=0, column=1, sticky="ns", padx=10)

        detail_frame = tk.Frame(body, bg=BG)
        detail_frame.grid(row=0, column=2, sticky="nsew")
        detail_frame.rowconfigure(1, weight=1)
        detail_frame.columnconfigure(0, weight=1)
        tk.Label(detail_frame, text="上下文与来源", bg=BG, fg=ACCENT, font=("Microsoft YaHei", 10, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.detail = tk.Text(
            detail_frame,
            wrap="word",
            font=("Microsoft YaHei", 10),
            bg=WIDGET_BG,
            fg=FG,
            insertbackground=FG,
            relief="flat",
            borderwidth=0,
            padx=12,
            pady=10,
            state="disabled",
        )
        self.detail.grid(row=1, column=0, sticky="nsew")

        self.status = tk.Label(self.root, text="加载模型中...", bg=BG, fg=MUTED, font=("Microsoft YaHei", 8))
        self.status.pack(anchor="e", padx=18, pady=(0, 8))

    def _load_searcher_async(self) -> None:
        def run() -> None:
            try:
                self.searcher = TermSearcher(self.data_dir / "index")
                self.queue.put(("status", "就绪"))
            except Exception as exc:
                self.queue.put(("error", f"索引加载失败: {exc}"))

        threading.Thread(target=run, daemon=True).start()

    def _do_search(self) -> None:
        query = self.query_entry.get().strip()
        if not query:
            return
        if not self.searcher:
            self.status.config(text="模型仍在加载中...")
            return

        self.request_id += 1
        request = (
            self.request_id,
            query,
            int(self.top_k.get()),
            bool(self.use_rewrite.get()),
            bool(self.use_llm.get()),
        )
        self._clear_results()
        if self.loading:
            # Keep the latest submission instead of silently dropping it.
            self.pending_search = request
            self.status.config(text=f"等待查询: {query}")
            return
        self._start_search(request)

    def _start_search(self, request: tuple[int, str, int, bool, bool]) -> None:
        request_id, query, top_k, use_rewrite, use_llm = request
        self.loading = True
        self.active_request_id = request_id
        self.status.config(text=f"查询中: {query}")

        def run() -> None:
            try:
                results = self.searcher.search(
                    query,
                    top_k,
                    llm_rewrite=use_rewrite,
                    llm_rerank=use_llm,
                )
                self.queue.put(("results", (request_id, results)))
            except Exception as exc:
                self.queue.put(("error", (request_id, f"查询失败: {exc}")))

        threading.Thread(target=run, daemon=True).start()

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "status":
                    self.status.config(text=str(payload), fg=MUTED)
                elif kind == "results":
                    request_id, results = payload
                    if request_id != self.active_request_id:
                        continue
                    self._finish_search()
                    if self.pending_search:
                        self._run_pending_search()
                    elif request_id == self.request_id:
                        self._show_results(results)
                        self.status.config(text=f"完成：{len(results)} 条结果", fg=MUTED)
                elif kind == "error":
                    request_id, message = payload
                    if request_id != self.active_request_id:
                        continue
                    self._finish_search()
                    if self.pending_search:
                        self._run_pending_search()
                    elif request_id == self.request_id:
                        self.status.config(text=message, fg=ERR)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _finish_search(self) -> None:
        self.loading = False
        self.active_request_id = None

    def _run_pending_search(self) -> None:
        request = self.pending_search
        self.pending_search = None
        if request is not None:
            self._start_search(request)

    def _clear_results(self) -> None:
        self.results_by_item.clear()
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._set_detail("")

    def _show_results(self, results: list[dict]) -> None:
        for result in results:
            values = (
                result.get("rank", ""),
                result.get("term_en", ""),
                result.get("score", ""),
                result.get("frequency", ""),
                result.get("document_count", ""),
                result.get("term_zh_optional", ""),
            )
            item_id = self.tree.insert("", "end", values=values)
            self.results_by_item[item_id] = result
        first = self.tree.get_children()
        if first:
            self.tree.selection_set(first[0])
            self.tree.focus(first[0])
            self._on_select()

    def _on_select(self, _event=None) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        result = self.results_by_item.get(selected[0], {})
        detail = (
            f"{result.get('term_en', '')}\n\n"
            f"中文提示: {result.get('term_zh_optional', '') or '-'}\n"
            f"主题: {result.get('topic_cluster', '')}\n"
            f"频次: {result.get('frequency', '')}    文档数: {result.get('document_count', '')}\n"
            f"Qwen评分: {result.get('llm_score', '-') or '-'}\n"
            f"Qwen理由: {result.get('llm_reason', '-') or '-'}\n"
            f"改写查询: {result.get('rewritten_query', '-') or '-'}\n"
            f"来源: {result.get('source_papers', '')}\n\n"
            f"示例句:\n{result.get('example_sentence', '')}"
        )
        self._set_detail(detail)

    def _set_detail(self, text: str) -> None:
        self.detail.config(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.config(state="disabled")

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    QueryApp().run()


if __name__ == "__main__":
    main()
