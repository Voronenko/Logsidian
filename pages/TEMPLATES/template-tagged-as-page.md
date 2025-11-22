Tagged as page:
```dataviewjs  
const tag = dv.current().file.name.toLowerCase();

dv.table(
  ["File", "Modified"],
  dv.pages()
    .where(p => p.file.tags.some(t => t.toLowerCase().includes(tag)))
    .sort(p => p.file.mtime, 'desc') // newest first
    .map(p => [
      p.file.link,
      p.file.mtime.toLocaleString()
    ])
);
```