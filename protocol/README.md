# Protocol of the confirmation

| file | content |
|---|---|
| `CRITERIOS_CONFIRMACION.md` | the protocol, as it was written and hashed (Spanish) |
| `PROTOCOL.md` | English translation |
| `frozen_2026-11-22.tar.gz` | the 34 files of code and the protocol, as recorded on 22 November 2026 |
| `SHA256SUMS` | their checksums in that record |
| `checksum_log.txt` | the complete record of checksums, one block per change (Spanish headings; one local path shortened) |
| `changes_log.md` | every change during the runs, with date and reason (translated) |

To check the files:

```bash
tar xzf frozen_2026-11-22.tar.gz
shasum -a 256 -c SHA256SUMS
```

The record was not deposited with a service that time-stamps it, so the dates rest on the author's word. The record also lists the plan of corrections and the queue runner, two local files that are not archived here.
