# Second Read on a short sample article, with findings from one real review.
# Nothing runs live here: every finding line is pulled with grep from
# docs/sample-report-short.md, the saved output of
#   secondread review docs/sample-article.md --profile opinion
# Regenerate from the repository root with: vhs docs/demo.tape
# Needs vhs (https://github.com/charmbracelet/vhs).
Output docs/demo.gif

Set Shell "bash"
Set FontSize 18
Set Width 1100
Set Height 760
Set Padding 20
Set TypingSpeed 35ms
Set Theme "Builtin Dark"

Hide
Type@1ms `cd docs && PS1='$ ' && k() { printf '\n\033[1;36m%s\033[0m  %s\n' "$1" "$(grep -m1 -oE "$2" sample-report-short.md)" | fold -s -w 94; }`
Enter
Type@1ms `key-findings() { grep -m1 -oE 'Findings by severity:.*' sample-report-short.md | tr -d '*' | fold -s -w 94; k '1 Factual error' 'Mj[^ ]*llby won the 2025 Allsvenskan with 75 points, not 73\.'; k '2 Unsupported' 'Fotbollskanalen calls him .Norrmannen. \(the Norwegian\).*so .Danish. is wrong\.'; k '3 Unsupported' 'No source supports the universal claim[^.]*\.'; k '4 Strong rebuttal' 'The author gives no evidence for the contrary label[^.]*\.'; k '5 Strong rebuttal' '.Fought once. is contradicted by the evidence\.'; k '6 Strong rebuttal' 'The claim is an absolute [^a-z]*always lose half[^ ]* The evidence doesn[^ ]*t support it\.'; k '7 Consider' 'The market-notices-everything claim is contradicted by the retrieved material\.'; k '8 Style' '[^ ]*the sum of it[^ ]*s parts[^a-z]*the sum of its parts[^ :]*'; k '9 Consider' 'The model also recognises it as Sun Tzu, The Art of War\.'; }`
Enter
Type@1ms "clear"
Enter
Sleep 500ms
Show

Type "cat sample-article.md | fold -s -w 94"
Enter
Sleep 4s
Type "clear"
Enter
Type "# All 9 findings from a real run, saved in docs/sample-report-short.md"
Enter
Sleep 1s
Type "key-findings"
Enter
Sleep 17s
