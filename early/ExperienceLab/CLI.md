# Local command line

Experience Graph concept and architecture by Jijo John.

Run these commands from the extracted project directory with Node.js 20 or later. No packages or network connection are required. The CLI keeps all lessons and model weights in a local JSON file. The default file is `experience-model.json` in the current directory.

## Teach a personal inbox sorter

Choose two or more categories and give several examples of how you sort messages. Keep the same model path in each command.

```sh
node cli.js --model inbox.json init
node cli.js --model inbox.json teach "Please send the invoice for my last payment" Billing
node cli.js --model inbox.json teach "I need a copy of the invoice" Billing
node cli.js --model inbox.json teach "My login code expired" Access
node cli.js --model inbox.json teach "I need a new password to login" Access
node cli.js --model inbox.json ask "Please send a copy of my invoice"
node cli.js --model inbox.json --json ask "My login code is missing"
node cli.js --model inbox.json info
node cli.js --model inbox.json list
```

An answer is a learned category. The model score is a ranking signal, not a calibrated probability. Treat an abstention as a request for another example. Asking leaves the saved model unchanged. Add `--json` for machine-readable output including the abstention flag. If a text argument starts with a dash, place `--` before the text.

Repeat `teach` with the same input and a corrected answer to revise a lesson. Use `list` to check the current numeric ID before removing a lesson with `node cli.js --model inbox.json forget 3`. Replace 3 with the ID you intend to remove.

## Teach answers with several parts

Separate up to five answer parts with `|`. Quote the whole answer so your shell passes the separators to the program. The first lesson sets how many parts each subsequent answer needs. Keep the parts in the same order across lessons.

```sh
node cli.js --model shapes.json init
node cli.js --model shapes.json teach "kiv mip" "blue | circle"
node cli.js --model shapes.json teach "dax tov" "red | triangle"
node cli.js --model shapes.json teach "dax mip" "red | circle"
node cli.js --model shapes.json ask "kiv tov"
```

This example predicts `blue | triangle`, a combination absent from training. Use `--json ask` to see the ranking for each part and the experiences that contributed to the answer.

## Import several lessons

Save the following as UTF-8 text in `lessons.jsonl`, with one JSON object per line.

```jsonl
{"text":"I want a receipt for my payment","answer":"Billing"}
{"text":"The password reset link expired","answer":"Access"}
```

Run `node cli.js --model inbox.json import lessons.jsonl`. Imports run in file order. A later lesson can correct an earlier one. The CLI saves only after the whole batch succeeds. Use up to 80 rows and 1 MiB per batch, with up to 320 characters and 48 distinct retained terms per input. Each answer can contain up to 80 characters in total, including spaces around separators. The model holds up to 80 examples.

## File safety

The model includes your original text. Keep a private backup before making major changes. Use a local folder on a filesystem that supports hard links and atomic renames. Initialization refuses to replace an existing path. A writer holds a sibling `.lock` file containing its process ID, stages and validates a checkpoint, then commits the change. If a crash leaves the lock behind, verify that no process is writing to the model before removing only that lock file. Regular JSON model files up to 64 MiB are supported.

Run `node cli-test.js` to test the CLI in an isolated temporary directory. The test leaves your own models untouched.
