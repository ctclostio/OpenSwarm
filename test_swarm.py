"""Offline tests: a local server stands in for OpenRouter and GitHub. Run: python -m unittest"""
import contextlib, glob, io, json, os, sys, tarfile, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import swarm


def reply(text, **choice):
    return 200, {"choices": [{"message": {"content": text}, "finish_reason": "stop", **choice}], "usage": {"cost": 0}}


def tarball(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo("repo-HEAD/" + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, body, headers=(), cut=0):
        if hasattr(body, "__next__"):  # an endless reply
            self.send_response(status)
            self.end_headers()
            with contextlib.suppress(OSError):
                for part in body:
                    self.wfile.write(part)
            return
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(raw) + cut))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/key":
            self.send(200, {"data": {"free_model_daily_requests": self.server.quota}})
        elif self.path == "/models":
            self.send(200, {"data": self.server.models})
        elif self.path.endswith("/tar.gz/HEAD") and self.server.repo is not None:
            self.send(200, self.server.repo)
        else:
            self.send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.lock:
            self.server.requests.append(body)
        self.send(*self.server.answer(body))


class SwarmTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.lock = threading.Lock()
        self.server.requests, self.server.models, self.server.repo = [], [], None
        self.server.quota = {"used": 0, "limit": 50, "remaining": 50}
        self.server.answer = self.answer
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp, self.out = tmp.name, os.path.join(tmp.name, "runs")
        url = f"http://127.0.0.1:{self.server.server_port}"
        for patch in (mock.patch.object(swarm, "BASE", url), mock.patch.object(swarm, "GITHUB", url),
                      mock.patch.object(swarm.random, "uniform", lambda a, b: 0),
                      mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test"})):
            patch.start()
            self.addCleanup(patch.stop)

    def answer(self, body):
        """Default server behaviour: plan, work, merge."""
        system = body["messages"][0]["content"]
        if system.startswith("You split"):
            return reply('Sure: ["part one", "part two", "part three"]')
        return reply("MERGED" if system.startswith("You merge") else "WORK")

    def cli(self, *argv):
        """Run the command line. Return (exit code, stdout, stderr)."""
        out, err = (io.TextIOWrapper(io.BytesIO(), encoding="utf-8") for _ in range(2))
        with mock.patch.object(sys, "argv", ["swarm.py", *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = swarm.main()
            except SystemExit as e:
                code = e.code
        texts = []
        for stream in (out, err):
            stream.flush()
            texts.append(stream.buffer.getvalue().decode("utf-8"))
        return (code, *texts)

    def go(self, *argv):
        return self.cli(*argv, "--out", self.out)

    def saved(self):
        with open(glob.glob(os.path.join(self.out, "*.json"))[0], encoding="utf-8") as f:
            return json.load(f)

    def write(self, name, text):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def ask(self, *models, budget=20):
        return swarm.Client("sk-test", budget).ask(list(models), "s", "u", 100)

    # whole runs

    def test_run_plans_works_and_merges(self):
        code, out, _ = self.go("run", "task", "--workers", "3")
        self.assertEqual(code, 0)
        self.assertIn("MERGED", out)
        self.assertIn("3 of 3 workers finished, 5 calls used", out)
        self.assertEqual(self.saved()["final"], "MERGED")
        self.assertEqual(len(glob.glob(os.path.join(self.out, "*.md"))), 1)

    def test_every_request_is_capped_at_zero_cost(self):
        self.go("run", "task", "--workers", "3")
        self.assertEqual(len(self.server.requests), 5)
        for body in self.server.requests:
            self.assertTrue(body["model"].endswith(":free"))
            self.assertEqual(body["provider"]["max_price"], {"prompt": 0, "completion": 0})
            self.assertEqual(body["plugins"], [{"id": "web", "enabled": False}])

    def test_files_skip_the_planner(self):
        paths = [self.write(f"{n}.py", f"print('{n}')") for n in "ab"]
        code, _, _ = self.go("run", "task", "--files", *paths)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.server.requests), 3)  # 2 workers + merge

    def test_one_failed_worker_keeps_the_others(self):
        def answer(body):
            if "part two" in body["messages"][1]["content"] and "Your part" in body["messages"][1]["content"]:
                return 429, {"error": "not an object"}
            return self.answer(body)
        self.server.answer = answer
        code, out, _ = self.go("run", "task", "--workers", "3")
        self.assertEqual(code, 1)
        self.assertIn("2 of 3 workers finished", out)
        self.assertEqual(self.saved()["final"], "MERGED")
        self.assertIn("part two", self.server.requests[-1]["messages"][1]["content"])  # merger told of the gap

    def test_any_merge_error_keeps_the_parts(self):
        self.server.answer = lambda body: (429, {"error": "not an object"}) \
            if body["messages"][0]["content"].startswith("You merge") else self.answer(body)
        code, out, _ = self.go("run", "task", "--workers", "3")
        self.assertEqual(code, 1)
        self.assertIn("Merge failed", out)
        self.assertEqual(len(self.saved()["results"]), 3)

    def test_ctrl_c_exits_at_once(self):
        def interrupt(seconds):
            if threading.current_thread() is threading.main_thread():
                raise KeyboardInterrupt

        def slow(body):
            threading.Event().wait(0.3)
            return reply("ok")
        self.server.answer = slow
        with mock.patch.object(swarm.time, "sleep", interrupt), \
                mock.patch.object(swarm.os, "_exit", side_effect=SystemExit(130)) as leave:
            _, _, err = self.go("run", "task", "--files", self.write("a.py", "a"))
        leave.assert_called_once_with(130)
        self.assertIn("Interrupted.", err)

    def test_saves_a_reply_with_a_broken_character(self):
        self.server.answer = lambda body: reply("bad \ud83d") if "Your part" in body["messages"][1]["content"] \
            else self.answer(body)
        self.assertEqual(self.go("run", "task", "--workers", "3")[0], 0)
        self.assertEqual(self.saved()["results"][0]["output"], "bad ?")

    def test_review_numbers_lines_and_filters_files(self):
        self.server.repo = tarball({"src/a.py": b"one\r\n\x0c\r\nthree", "README.md": b"no",
                                    "big.py": b"x" * 1_000_000, "node_modules/x.js": b"no"})
        code, out, err = self.go("review", "own/repo")
        self.assertEqual(code, 0)
        self.assertIn("big.py: skipped", err)
        self.assertIn("own/repo: 1 code files", out)
        self.assertIn("=== src/a.py ===\n1: one\n2: \x0c\n3: three", self.server.requests[0]["messages"][1]["content"])

    # refusals before any call is spent

    def assertNoCalls(self, code_text, result):
        self.assertIn(code_text, f"{result[0]} {result[2]}")
        self.assertEqual(self.server.requests, [])

    def test_refuses_paid_models(self):
        self.assertNoCalls("Refusing", self.go("run", "task", "--worker-model", "openai/gpt-5"))

    def test_refuses_when_quota_is_short(self):
        self.server.quota = {"limit": 50, "remaining": 4}
        self.assertNoCalls("Not enough left", self.go("run", "task", "--workers", "3"))

    def test_max_calls_zero_means_zero(self):
        self.assertNoCalls("budget of 0 calls", self.go("run", "task", "--max-calls", "0"))

    def test_unusable_out_folder(self):
        self.assertNoCalls("--out", self.cli("run", "task", "--out", self.write("taken", "")))

    def test_mistyped_file(self):
        good = self.write("a.py", "x")
        self.assertNoCalls("nothing matched", self.go("run", "task", "--files", good, good + "x"))

    def test_bad_repo_downloads(self):
        good = tarball({"a.py": os.urandom(5000)})
        for raw in (None, b"<html>login</html>", good[:len(good) // 2]):
            with self.subTest(raw=raw and raw[:10]):
                self.server.repo = raw
                self.assertNoCalls("Could not download", self.go("review", "own/repo"))
        self.assertNoCalls("OWNER/REPO", self.go("review", "https://github.com/own/repo"))

    # one question to the models

    def test_falls_back_to_the_next_model(self):
        bad = {
            "server error": (503, {"error": {"message": "busy"}}),
            "error in a 200": (200, {"error": {"code": 502, "message": "bad gateway"}}),
            "failed part way": reply("half an ans", finish_reason="error", error={"message": "lost"}),
            "empty": reply(""),
            "cut off": (200, {}, (), 50),
            "cut off error": (500, {}, (), 50),
        }
        for name, answer in bad.items():
            with self.subTest(name), contextlib.redirect_stderr(io.StringIO()):
                self.server.answer = lambda body: answer if body["model"] == "a:free" else reply("ok")
                self.assertEqual(self.ask("a:free", "b:free"), ("ok", "b:free"))

    def test_blanks_do_not_keep_a_call_alive(self):
        def answer(body):
            return (200, (b" " for _ in iter(lambda: threading.Event().wait(0.05), True))) \
                if body["model"] == "a:free" else reply("ok")
        self.server.answer = answer
        with mock.patch.object(swarm, "MAX_SECONDS", 0.3), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.ask("a:free", "b:free"), ("ok", "b:free"))
        self.assertIn("no answer after 0.3 seconds", err.getvalue())

    def test_stops_for_good(self):
        fatal = {
            "cost": (200, {"choices": [{"message": {"content": "x"}}], "usage": {"cost": 0.01}}),
            "rejected the API key": (401, {}),
            "balance is negative": (402, {}),
            "used up": (429, {"error": {"message": "Rate limit exceeded: free-models-per-day"}}),
        }
        for text, answer in fatal.items():
            with self.subTest(text):
                self.server.requests.clear()
                self.server.answer = lambda body: answer
                with self.assertRaisesRegex(swarm.Stop, text):
                    self.ask("a:free", "b:free")
                self.assertEqual(len(self.server.requests), 1)

    def test_per_minute_limit_waits_on_the_same_model(self):
        limited = (429, {"error": {"message": "Rate limit exceeded: free-models-per-min."}}, [("X-RateLimit-Reset", "0")])
        self.server.answer = lambda body: limited if len(self.server.requests) == 1 else reply("ok")
        self.assertEqual(self.ask("a:free", "b:free"), ("ok", "a:free"))

    def test_budget_counts_retries(self):
        self.server.answer = lambda body: (503, {})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(swarm.Stop, "budget of 3"):
            self.ask("a:free", "b:free", budget=3)
        self.assertEqual(len(self.server.requests), 3)

    def test_marks_cut_off_text_and_drops_control_codes(self):
        self.server.answer = lambda body: reply("a\x1b]52;c;aGk=\x07\tb\nc", finish_reason="length")
        self.assertEqual(self.ask("a:free")[0], "a]52;c;aGk=\tb\nc\n\n[cut off at the token limit]")

    # small pieces

    def test_api_key_is_trimmed(self):
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test\r\n"}):
            code, out, err = self.cli("quota")
        self.assertEqual((code, err), (0, ""))
        self.assertIn('"remaining": 50', out)

    def test_models_lists_only_free_ones(self):
        free, paid = {"prompt": "0", "completion": "0"}, {"prompt": "0.1", "completion": "0"}
        self.server.models = [{"id": "a/b:free", "pricing": free}, {"id": "c/d", "pricing": free},
                              {"id": "e/f:free", "pricing": paid}]
        code, out, _ = self.cli("models")
        self.assertEqual((code, len(out.splitlines())), (0, 1))
        self.assertIn("a/b:free", out)

    def test_parse_subtasks(self):
        self.assertEqual(swarm.parse_subtasks('See [1]: ["a", " b ", 3, "c"]', 2), ["a", "b"])
        self.assertEqual(swarm.parse_subtasks("no list [here", 2), [])

    def test_split_files(self):
        with mock.patch.object(swarm, "MAX_FILE_CHARS", 10), contextlib.redirect_stderr(io.StringIO()) as err:
            bins = swarm.split_files([("big", "x" * 25), ("small", "y"), ("empty", "")], 1)
        self.assertEqual(bins, [[10, [("big", "x" * 10)]]])
        self.assertIn("small: skipped", err.getvalue())
        self.assertEqual(len(swarm.split_files([("a", "x"), ("b", ""), ("c", "")], 3)), 2)  # no worker without files


if __name__ == "__main__":
    unittest.main()
