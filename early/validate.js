const html=require('fs').readFileSync('PieceByPiece.html','utf8'), assert=require('node:assert/strict');
const elements=Object.fromEntries(Array.from(html.matchAll(/ id="(\w+)"/g),m=>[m[1],{}]));
elements.query.children=[{},{},{}];
const document={getElementById:id=>elements[id]};
eval(html.split('<script>')[1].split('</script>')[0]+ `
function show(){console.log($('answer').textContent,$('scores').innerHTML.replace(/<[^>]+>/g,' '))}
show();assert.equal($('answer').textContent,'1 red triangle');
$('next').onclick(); show();assert.equal($('answer').textContent,'1 blue triangle');
$('all').onclick(); show();assert($('scores').innerHTML.includes('54 / 54'));
$('random').onclick();assert.equal($('type').textContent,'Unseen phrase');
$('reroll').onclick();show();
$('reset').onclick();show();
$('custom').onclick();show();assert.equal($('type').textContent,'Already taught');
$('query').children[0].value='3';$('query').onchange();assert.equal($('answer').textContent,'Needs a lesson');
$('all').onclick();show();
benchmark().then(r=>{console.log(r);assert.equal(r[0].correct,5397);assert.equal(r[1].correct,1463)});
`);
