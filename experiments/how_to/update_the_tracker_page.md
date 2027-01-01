# Update the tracker page

The tracker page is the master copy of the written record. Its link is in `CLAUDE.md`, one folder above this repository.

The page explains itself. Read `guide/updating` in its database first. It says which document holds what, and the text format for steps and tests.

- In Claude Code, use the Artifact tool with the page's link. Its `read_db` and `write_db` actions read and write the database.
- In a claude.ai chat, the same actions are the tools `db_get`, `db_list`, `db_query` and `db_write`.

You shouldn't need to change the page's own code. The steps, tests, timeline, decisions, findings and scores are all data.

Never write to `my_words`. That's where Brandon's own notes and interpretations are kept.

## If you can't reach the page

Say so in chat. Then write what you would have put on the page into a dated file in `waiting_for_the_page/`, one folder above this repository. The morning check lists those files on the page.
