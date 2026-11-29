from __future__ import annotations

import io
import unittest
from dataclasses import replace

from mico.themes import get_theme
from mico.ui import (
    UI,
    ansi_color,
    ansi_background,
    color_enabled,
    detect_truecolor,
    display_width,
    input_chunks,
    input_cursor,
    make_ui,
    paint,
    paint_background,
    short_model_name,
)


class Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


class TestColor(unittest.TestCase):
    def test_truecolor(self):
        self.assertEqual(ansi_color("#60a5fa"), "\x1b[38;2;96;165;250m")

    def test_fallback_color(self):
        self.assertEqual(ansi_color("#60a5fa", False), "\x1b[94m")

    def test_paint_disabled(self):
        self.assertEqual(paint("текст", "#60a5fa", enabled=False), "текст")

    def test_paint_truecolor(self):
        self.assertEqual(
            paint("текст", "#60a5fa"),
            "\x1b[38;2;96;165;250mтекст\x1b[0m",
        )

    def test_auto_tty(self):
        self.assertTrue(color_enabled("auto", Tty(), env={}))

    def test_auto_pipe(self):
        self.assertFalse(color_enabled("auto", io.StringIO(), env={}))

    def test_no_color(self):
        self.assertFalse(color_enabled("auto", Tty(), env={"NO_COLOR": "1"}))

    def test_always_overrides_no_color(self):
        self.assertTrue(color_enabled("always", io.StringIO(), env={"NO_COLOR": "1"}))

    def test_never(self):
        self.assertFalse(color_enabled("never", Tty(), env={}))

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            color_enabled("sometimes", Tty(), env={})

    def test_truecolor_detection(self):
        self.assertTrue(detect_truecolor({"COLORTERM": "truecolor"}))
        self.assertTrue(detect_truecolor({"TERM": "xterm-direct"}))
        self.assertFalse(detect_truecolor({"TERM": "xterm-256color"}))


class TestUI(unittest.TestCase):
    def test_display_width_counts_terminal_cells(self):
        self.assertEqual(display_width("👤"), 2)
        self.assertEqual(display_width("🤖"), 2)
        self.assertEqual(display_width("тест"), 4)
        self.assertEqual(display_width("a\u0301"), 1)
        self.assertEqual(display_width("\x1b[31m👤\x1b[0m"), 2)

    def test_terminal_user_box(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=30)
        ui.user_start()
        output.write(ui.prompt())
        ui.user_end()
        text = output.getvalue()
        self.assertIn("Вы", text)
        self.assertIn("╭", text)
        self.assertIn("╰", text)
        self.assertIn("│ › ", text)

    def test_line_prompt(self):
        output = io.StringIO()
        ui = UI(get_theme("line"), color=False, stream=output, width=30)
        ui.user_start()
        self.assertEqual(ui.prompt(), "▌ ")
        ui.user_end()
        self.assertEqual(output.getvalue(), "")

    def test_assistant_box_has_body_lines(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=30)
        ui.assistant("print(1)\nprint(2)")
        text = output.getvalue()
        self.assertIn("🤖 ASSISTANT", text)
        self.assertIn("│ print(1)", text)
        self.assertIn("│ print(2)", text)

    def test_terminal_user_message_is_one_card(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=40)
        ui.user_message("привет", "21:06:01")
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("╭─ 👤 USER  21:06:01"))
        self.assertTrue(lines[1].startswith("│ "))
        self.assertIn("привет", lines[1])
        self.assertTrue(lines[2].startswith("╰"))

    def test_terminal_cards_align_with_wide_emoji(self):
        width = 40
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=width)

        ui.user_message("Привет 👋", "21:06:01")
        user_lines = output.getvalue().splitlines()
        self.assertTrue(all(display_width(line) == width for line in user_lines))

        output.seek(0)
        output.truncate(0)
        ui.assistant("Ответ 👋", "21:06:04")
        assistant_lines = output.getvalue().splitlines()
        self.assertTrue(all(display_width(line) == width for line in assistant_lines))

    def test_line_assistant(self):
        output = io.StringIO()
        ui = UI(get_theme("line"), color=False, stream=output, width=30)
        ui.assistant("ответ")
        text = output.getvalue()
        self.assertTrue(text.startswith("▌   ответ"))
        self.assertIn("ответ", text)
        self.assertNotIn("Mico", text)
        self.assertNotIn("╭", text)

    def test_line_user_message_is_one_block(self):
        output = io.StringIO()
        ui = UI(get_theme("line"), color=False, stream=output, width=30)
        ui.user_message("первая строка\nвторая строка", "20:52:16")
        lines = output.getvalue().splitlines()
        self.assertIn("▌   👤 USER  20:52:16", lines[0])
        self.assertTrue(lines[1].startswith("▌   первая строка"))
        self.assertTrue(lines[2].startswith("▌   вторая строка"))

    def test_tool_and_error_use_stderr(self):
        output = io.StringIO()
        errors = io.StringIO()
        ui = UI(
            get_theme("terminal"),
            color=False,
            stream=output,
            err_stream=errors,
        )
        ui.tool("read_file")
        ui.error("Ошибка: тест")
        text = errors.getvalue()
        self.assertIn("[инструмент: read_file]", text)
        self.assertIn("Ошибка: тест", text)
        self.assertEqual(output.getvalue(), "")

    def test_line_tool_uses_yellow_message_block(self):
        output = io.StringIO()
        errors = io.StringIO()
        ui = UI(
            get_theme("line"),
            color=False,
            stream=output,
            err_stream=errors,
            width=40,
        )
        ui.tool("Поиск в документации")
        lines = errors.getvalue().splitlines()
        self.assertIn("🔧 TOOL", lines[0])
        self.assertTrue(lines[0].startswith("▌   "))
        self.assertTrue(lines[1].startswith("▌     Поиск"))
        self.assertEqual(output.getvalue(), "")

    def test_make_ui_disables_color_for_pipe(self):
        ui = make_ui("terminal", "auto", stream=io.StringIO(), env={})
        self.assertFalse(ui.color)
        self.assertFalse(ui.truecolor)

    def test_make_ui_forces_truecolor(self):
        ui = make_ui(
            "line",
            "always",
            stream=io.StringIO(),
            env={"COLORTERM": "truecolor"},
        )
        self.assertTrue(ui.color)
        self.assertTrue(ui.truecolor)

    def test_make_ui_pipe_is_plain(self):
        ui = make_ui("terminal", "auto", stream=io.StringIO(), env={})
        self.assertTrue(ui.plain)

    def test_make_ui_tty_uses_layout(self):
        ui = make_ui("terminal", "always", stream=Tty(), env={})
        self.assertFalse(ui.plain)

    def test_plain_keeps_old_format(self):
        output = io.StringIO()
        ui = UI(
            get_theme("terminal"),
            color=False,
            plain=True,
            stream=output,
            width=30,
        )
        ui.user_start()
        prompt = ui.prompt()
        ui.user_end()
        ui.assistant("ответ")
        self.assertEqual(prompt, "mico> ")
        self.assertEqual(output.getvalue(), "ответ\n")

    def test_question_is_painted(self):
        ui = UI(get_theme("terminal"), color=True, truecolor=True)
        self.assertEqual(
            ui.question("Подтвердить? "),
            "\x1b[38;2;250;204;21mПодтвердить? \x1b[0m",
        )

    def test_assistant_is_full_box(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=30)
        ui.assistant("привет", "21:06:04")
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("╭─ 🤖 ASSISTANT  21:06:04"))
        self.assertTrue(lines[1].startswith("│ "))
        self.assertTrue(lines[1].endswith(" │"))
        self.assertIn("привет", lines[1])
        self.assertTrue(lines[2].startswith("╰"))
        for line in lines:
            self.assertEqual(display_width(line), 30)

    def test_assistant_wraps_long_line(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=30)
        ui.assistant("а" * 60)
        lines = output.getvalue().splitlines()
        self.assertGreater(len(lines), 3)
        for line in lines:
            self.assertEqual(display_width(line), 30)
        body = "".join(line[2:-2].rstrip() for line in lines[1:-1])
        self.assertEqual(body, "а" * 60)

    def test_assistant_keeps_indent_on_wrap(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=30)
        ui.assistant("    " + "б" * 40)
        lines = output.getvalue().splitlines()
        self.assertTrue(lines[1].startswith("│     б"))
        self.assertTrue(lines[2].startswith("│     б"))

    def test_line_theme_stays_raw(self):
        output = io.StringIO()
        ui = UI(get_theme("line"), color=False, stream=output, width=30)
        ui.assistant("а" * 60)
        text = output.getvalue()
        lines = text.splitlines()
        self.assertGreater(len(lines), 1)
        self.assertTrue(all(line.startswith("▌   ") for line in lines))
        self.assertEqual("".join(line[4:] for line in lines), "а" * 60)
        self.assertNotIn("│", text)

    def test_make_ui_passes_width(self):
        ui = make_ui("terminal", "auto", stream=io.StringIO(), env={}, width=120)
        self.assertEqual(ui._line_width(), 120)

    def test_input_chunks(self):
        self.assertEqual(input_chunks("abc", 10), ["abc"])
        self.assertEqual(input_chunks("abcdefgh", 10), ["abcd", "efgh"])
        self.assertEqual(input_chunks("", 10), [""])

    def test_input_cursor(self):
        self.assertEqual(input_cursor("abc", 1, 10), (0, 5))
        self.assertEqual(input_cursor("abcdefgh", 8, 10), (1, 8))

    def test_input_chunks_wrap_on_words(self):
        self.assertEqual(input_chunks("привет мир", 12), ["привет", "мир"])
        self.assertEqual(input_chunks("abcdefgh", 10), ["abcd", "efgh"])

    def test_input_chunks_keep_newlines(self):
        self.assertEqual(input_chunks("a\nb", 10), ["a", "b"])
        self.assertEqual(input_chunks("a\n", 10), ["a", ""])

    def test_input_cursor_across_word_wrap(self):
        self.assertEqual(input_cursor("привет мир", 6, 12), (0, 10))
        self.assertEqual(input_cursor("привет мир", 7, 12), (1, 4))
        self.assertEqual(input_cursor("привет мир", 10, 12), (1, 7))

    def test_line_prompt_wraps_words(self):
        ui = UI(get_theme("line"), color=False, width=20)
        block = ui.line_prompt_block("привет мир привет мир")
        self.assertEqual(len(block), 2)
        self.assertTrue(block[0].startswith("▌ › привет мир"))
        self.assertTrue(block[1].startswith("▌   привет мир"))

    def test_input_lines_show_mode_label(self):
        ui = UI(get_theme("terminal"), color=False, stream=io.StringIO(), width=30)
        build = ui.input_lines("привет", mode="build")
        self.assertTrue(build[0].startswith("│ build › привет"))
        plan = ui.input_lines("привет", mode="plan")
        self.assertTrue(plan[0].startswith("│ plan › привет"))

    def test_input_lines_mode_colors(self):
        ui = UI(
            get_theme("terminal"),
            color=True,
            truecolor=True,
            stream=io.StringIO(),
            width=30,
        )
        build = ui.input_lines("привет", mode="build")
        self.assertIn(ansi_color("#c084fc"), build[0])
        self.assertIn(ansi_color("#7c3aed"), build[0])
        plan = ui.input_lines("привет", mode="plan")
        self.assertIn(ansi_color("#60a5fa"), plan[0])
        self.assertIn(ansi_color("#2b6cb0"), plan[0])

    def test_input_lines_mode_placeholder_and_pad(self):
        ui = UI(get_theme("terminal"), color=False, stream=io.StringIO(), width=30)
        empty = ui.input_lines("", mode="build")
        self.assertTrue(empty[0].startswith("│ build › Введите"))
        self.assertTrue(all(line.endswith(" │") for line in empty))
        long = ui.input_lines("а" * 30, mode="build")
        self.assertEqual(len(long), 2)
        self.assertTrue(long[1].startswith("│" + " " * 9))
        self.assertTrue(all(len(line) == 30 for line in long))

    def test_input_cursor_with_mode_pad(self):
        ui = UI(get_theme("terminal"), color=False, stream=io.StringIO(), width=30)
        self.assertEqual(ui.input_cursor("привет", 6, "build"), (1, 16))
        self.assertEqual(ui.input_cursor("привет", 6, "plan"), (1, 15))
        self.assertEqual(ui.input_cursor("привет", 6), (1, 10))

    def test_line_prompt_block_mode(self):
        ui = UI(get_theme("line"), color=False, width=24)
        build = ui.line_prompt_block("привет мир привет мир", mode="build")
        self.assertTrue(build[0].startswith("▌ build › привет"))
        self.assertTrue(build[1].startswith("▌" + " " * 9))
        self.assertEqual(
            ui.line_prompt_cursor("привет мир привет мир", 13, "build"),
            (1, 12),
        )
        empty = ui.line_prompt_block("", mode="plan")
        self.assertTrue(empty[0].startswith("▌ plan › Ваш запрос…"))

    def test_input_lines_and_render(self):
        ui = UI(get_theme("terminal"), color=False, stream=io.StringIO(), width=30)
        lines = ui.input_lines("а" * 48)
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("│ › " + "а" * 24))
        self.assertTrue(lines[1].startswith("│   " + "а" * 24))
        self.assertTrue(all(len(line) == 30 for line in lines))
        self.assertTrue(all(line.endswith(" │") for line in lines))
        block = ui.input_block("а" * 48)
        self.assertEqual(len(block), 4)
        self.assertEqual(len(block[0]), 30)
        self.assertEqual(len(block[-1]), 30)
        self.assertTrue(block[0].startswith("╭"))
        self.assertTrue(block[-1].startswith("╰"))
        out = ui.render_input(block, 1, 5, 0)
        self.assertTrue(out.startswith(block[0] + "\n" + block[1] + "\n" + block[2] + "\n" + block[3]))
        self.assertTrue(out.endswith("\x1b[2A\r\x1b[5C"))
        self.assertIn("\x1b[3A", ui.clear_input(4))
        self.assertEqual(ui.clear_input(4).count("\x1b[2K"), 4)
        self.assertTrue(ui.clear_input(4, 2).startswith("\x1b[2A"))
        redraw = ui.render_input(block, 1, 5, 4, previous_row=2)
        self.assertTrue(redraw.startswith(ui.clear_input(4, 2)))

    def test_terminal_input_has_placeholder(self):
        ui = UI(get_theme("terminal"), color=False, width=40)
        lines = ui.input_lines("")
        self.assertIn("Введите сообщение…", "".join(lines))

    def test_app_header_box(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=40)
        ui.app_header("Qwen3.5-9B")
        text = output.getvalue()
        self.assertIn("Qwen3.5-9B", text)
        self.assertIn("Online", text)
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith(">_ Qwen3.5-9B"))
        self.assertEqual(lines[1], "─" * 40)

    def test_app_header_line(self):
        output = io.StringIO()
        ui = UI(get_theme("line"), color=False, stream=output, width=40)
        ui.app_header("Qwen3.5-9B")
        text = output.getvalue()
        self.assertIn("Qwen3.5-9B", text)
        self.assertIn("Online", text)
        self.assertNotIn("╭", text)

    def test_app_header_uses_short_model_name(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=70)
        ui.app_header(
            "/home/max/models/qwen3-coder-30b/"
            "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
        )
        text = output.getvalue()
        self.assertIn("Qwen3-Coder-30B-A3B", text)
        self.assertNotIn("Instruct", text)
        self.assertNotIn("Q4_K_M", text)

    def test_short_model_name(self):
        self.assertEqual(
            short_model_name(
                "/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"
            ),
            "Qwen3-Coder-30B-A3B",
        )
        self.assertEqual(short_model_name("qwen3.5-9b-Q4_K_M.gguf"), "qwen3.5-9b")

    def test_app_header_plain(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, plain=True, stream=output, width=40)
        ui.app_header("Qwen3.5-9B")
        self.assertEqual(output.getvalue(), "")

    def test_message_header_box(self):
        ui = UI(get_theme("terminal"), color=False, width=40)
        header = ui.message_header("user", "21:45:12")
        self.assertIn("👤", header)
        self.assertIn("USER", header)
        self.assertIn("21:45:12", header)
        header = ui.message_header("assistant", "21:47:02")
        self.assertIn("🤖", header)
        self.assertIn("ASSISTANT", header)
        self.assertIn("21:47:02", header)

    def test_message_header_no_timestamp(self):
        ui = UI(get_theme("terminal"), color=False, width=40)
        ui.theme = replace(ui.theme, show_timestamps=False)
        header = ui.message_header("user", "21:45:12")
        self.assertIn("👤", header)
        self.assertIn("USER", header)
        self.assertNotIn("21:45:12", header)

    def test_line_message_header_has_bar_and_avatar(self):
        ui = UI(get_theme("line"), color=False, width=40)
        header = ui.message_header("assistant", "21:47:02")
        self.assertTrue(header.startswith("▌   "))
        self.assertIn("🤖 ASSISTANT", header)
        self.assertIn("21:47:02", header)

    def test_line_input_prompt_wraps_and_tracks_cursor(self):
        ui = UI(get_theme("line"), color=False, width=20)
        block = ui.line_prompt_block("а" * 20)
        self.assertEqual(len(block), 2)
        self.assertTrue(block[0].startswith("▌ › "))
        self.assertTrue(block[1].startswith("▌   "))
        self.assertEqual(ui.line_prompt_cursor("а" * 20, 20), (1, 8))
        empty = ui.line_prompt_block("")
        self.assertIn("Ваш запрос…", empty[0])

    def test_split_code_blocks_plain(self):
        ui = UI(get_theme("terminal"), color=False, width=40)
        segments = ui._split_code_blocks("просто текст без кода")
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["type"], "text")
        self.assertEqual(segments[0]["content"], "просто текст без кода")

    def test_split_code_blocks_with_code(self):
        ui = UI(get_theme("terminal"), color=False, width=40)
        segments = ui._split_code_blocks("текст ```python\nprint(1)\n``` конец")
        self.assertEqual(len(segments), 3)
        self.assertEqual(segments[0]["type"], "text")
        self.assertEqual(segments[0]["content"], "текст ")
        self.assertEqual(segments[1]["type"], "code")
        self.assertEqual(segments[1]["content"], "print(1)\n")
        self.assertEqual(segments[1]["lang"], "python")
        self.assertEqual(segments[2]["type"], "text")
        self.assertEqual(segments[2]["content"], " конец")

    def test_highlight_code_keywords(self):
        ui = UI(get_theme("terminal"), color=True, truecolor=True, width=40)
        lines = ui._highlight_code("def foo():\n    return 1", "python")
        self.assertIn("\x1b[38;2;198;120;221mdef\x1b[0m", lines[0])
        self.assertIn("\x1b[38;2;198;120;221mreturn\x1b[0m", lines[1])

    def test_highlight_code_strings(self):
        ui = UI(get_theme("terminal"), color=True, truecolor=True, width=40)
        lines = ui._highlight_code('x = "hello"', "python")
        self.assertIn("\x1b[38;2;152;195;121m", lines[0])

    def test_highlight_code_comments(self):
        ui = UI(get_theme("terminal"), color=True, truecolor=True, width=40)
        lines = ui._highlight_code("x = 1  # комментарий", "python")
        self.assertIn("\x1b[38;2;92;99;112m", lines[0])

    def test_highlight_code_js_keywords(self):
        ui = UI(get_theme("terminal"), color=True, truecolor=True, width=40)
        lines = ui._highlight_code(
            'const x = 1;\nfunction foo() { return x; }', "js"
        )
        self.assertIn("\x1b[38;2;198;120;221mconst\x1b[0m", lines[0])
        self.assertIn("\x1b[38;2;198;120;221mfunction\x1b[0m", lines[1])
        self.assertIn("\x1b[38;2;198;120;221mreturn\x1b[0m", lines[1])

    def test_highlight_code_js_strings_and_comments(self):
        ui = UI(get_theme("terminal"), color=True, truecolor=True, width=40)
        lines = ui._highlight_code(
            'let s = "hi";  // заметка', "javascript"
        )
        self.assertIn("\x1b[38;2;152;195;121m", lines[0])
        self.assertIn("\x1b[38;2;92;99;112m", lines[0])

    def test_highlight_code_ts_keywords(self):
        ui = UI(get_theme("terminal"), color=True, truecolor=True, width=40)
        lines = ui._highlight_code(
            "interface Foo {\n  name: string;\n}", "typescript"
        )
        self.assertIn("\x1b[38;2;198;120;221minterface\x1b[0m", lines[0])
        self.assertIn("\x1b[38;2;198;120;221mstring\x1b[0m", lines[1])

    def test_highlight_code_css_properties_and_comments(self):
        ui = UI(get_theme("terminal"), color=True, truecolor=True, width=40)
        lines = ui._highlight_code(
            "body {\n  color: red;  /* заметка */\n}", "css"
        )
        self.assertIn("\x1b[38;2;97;175;239mcolor\x1b[0m", lines[1])
        self.assertIn("\x1b[38;2;92;99;112m", lines[1])

    def test_highlight_code_unknown_lang_unchanged(self):
        ui = UI(get_theme("terminal"), color=True, truecolor=True, width=40)
        lines = ui._highlight_code("hello world", "cobol")
        self.assertEqual(lines, ["hello world"])

    def test_highlight_code_disabled_color(self):
        ui = UI(get_theme("terminal"), color=False, width=40)
        lines = ui._highlight_code("def foo(): return 1", "python")
        self.assertEqual(lines, ["def foo(): return 1"])

    def test_line_theme_code_is_highlighted(self):
        output = io.StringIO()
        ui = UI(get_theme("line"), color=True, truecolor=True, stream=output, width=40)
        ui.assistant("Код:\n```js\nconst x = 1;\n```")
        text = output.getvalue()
        self.assertIn("\x1b[38;2;198;120;221mconst\x1b[0m", text)

    def test_assistant_with_code_block(self):
        output = io.StringIO()
        ui = UI(get_theme("terminal"), color=False, stream=output, width=40)
        ui.assistant("Вот код:\n```python\nprint(1)\n```")
        text = output.getvalue()
        self.assertIn("🤖 ASSISTANT", text)
        self.assertIn("print(1)", text)
        self.assertNotIn("┌", text)
        self.assertNotIn("└", text)

    def test_code_block_uses_theme_background(self):
        output = io.StringIO()
        ui = UI(
            get_theme("terminal"),
            color=True,
            truecolor=True,
            stream=output,
            width=40,
        )
        ui.assistant("```python\nprint(1)\n```")
        self.assertIn(ansi_background("#1f2937"), output.getvalue())

    def test_background_color_helpers(self):
        self.assertEqual(
            ansi_background("#1f2937"), "\x1b[48;2;31;41;55m"
        )
        painted = paint_background("код", "#1f2937")
        self.assertTrue(painted.startswith("\x1b[48;2;31;41;55m"))
        self.assertTrue(painted.endswith("\x1b[0m"))

    def test_assistant_code_block_line_theme(self):
        output = io.StringIO()
        ui = UI(get_theme("line"), color=False, stream=output, width=40)
        ui.assistant("Код:\n```python\nprint(1)\n```")
        text = output.getvalue()
        self.assertIn("print(1)", text)
        self.assertNotIn("┌", text)


if __name__ == "__main__":
    unittest.main()
