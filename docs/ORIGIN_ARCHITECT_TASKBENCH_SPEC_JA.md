# ORIGIN Architect Taskbench データ仕様

## 目的

既存の1,152件のテンプレート拡張コーパスをすぐに増量するのではなく、独立した回答本文・出典情報・検証方法を持つ次世代の評価／学習候補データ形式を定義する。

## 1レコードの構造

各JSONL行は次の3要素を持つ。

- `metadata`: 一意ID、topic_id、task_type、review_status、provenance
- `messages`: user 1件、assistant 1件
- `verification`: 正解を機械検証できる方法、または検証不能であることの明示

task_type は explanation / comparison / procedure / math / programming / debugging / structured_output / counterexample / predicate_reasoning のいずれか。

verification.method は exact_match / numeric_tolerance / numeric_steps / logic_entailment / logic_proof / predicate_entailment / predicate_proof / json_value / python_ast / code_tests / not_machine_verifiable のいずれか。numeric_steps は expected.steps（重複しない name と有限の value の配列）および expected.final を要求し、任意の非負 tolerance を指定できる。logic_entailment は expected.premises と expected.conclusion に命題式を指定し、and / or / not と真偽値定数だけを許可したASTを最大12変数（最大4096割当）で全探索し、前提をすべて満たす割当で結論が偽にならないかを検査する。候補出力は {"entailed": true|false, "counterexample": null|{命題名: boolean}}。非導出の場合は全変数を割り当て、すべての前提を真、結論を偽にする反例を必須とする。導出可能の場合は counterexample=null とする。logic_proof は最大12変数の命題式を対象に、premise / assumption / and_intro / and_elim / double_negation_intro / double_negation_elim / modus_ponens / modus_tollens / implication_intro / contradiction / proof_by_contradiction / or_elim の限定規則で証明ステップを検査する。assumption は一意な scope を開き、implication_intro は現在の最内スコープの仮定IDを discharge で指定して、その仮定から参照行への含意を導入しスコープを閉じる。contradiction は互いに否定関係にある2式から False を導き、proof_by_contradiction は not 結論の仮定スコープ内で False が得られた場合に仮定を解除して結論を導く（古典論理の背理法）。各ステップは一意IDと先行ステップへの参照を持ち、未定義・未来の参照、閉じたスコープ内の行の再利用、誤った仮定解除、規則に合わない式、未解除スコープ、結論に到達しない証明を拒否する。証明は最大128ステップ、仮定スコープの入れ子は最大8階層に制限する。これは限定された構文と規則の証明トレース検査であり、完全な自然演繹体系や任意の論理式の証明器ではない。predicate_proof は同じ有限領域・単項述語・2〜4項関係述語・等号/不等号を用い、premise / assumption / and_intro / and_elim / or_intro / or_elim / modus_ponens / modus_tollens / implication_intro / contradiction / proof_by_contradiction / double_negation_intro / double_negation_elim / forall_elim / exists_intro / forall_intro / exists_assumption / exists_elim / equality_intro / equality_elim / relation_reflexivity / relation_symmetry / relation_transitivity で構成する最大128ステップの限定証明トレースを検査する。relation_properties は関係名ごとに reflexive / symmetric / transitive を明示し、宣言された性質が有限領域の関係外延を実際に満たす場合に限り対応する規則を許可する。relation_reflexivity は term で指定した個体について R(a,a)、relation_symmetry は from の R(a,b) から R(b,a)、relation_transitivity は from の R(a,b) と R(b,c) から R(a,c) を導く。性質が未宣言の場合や有限外延が宣言に反する場合は拒否する。 `relation_arities` は関係名ごとに2〜4の整数で引数数を明示できる。非空の関係ではタプルから引数数を推定し、明示値がある場合はタプルと一致することを要求する。空の関係で原子式として使用する場合、または関係性質を宣言する場合は `relation_arities` による明示が必須。これにより空の二項関係も扱える。`relation_inverses` は逆関係名から元の関係名への対応を宣言し、2〜4項関係の全引数を逆順にした外延が完全一致する場合だけ許可する。自己逆関係も、同一関係の外延が反転後と一致する場合に限り許可する。`relation_compositions` は `{\"result\":\"T\",\"left\":\"R\",\"right\":\"S\"}` の配列で合成関係を宣言し、R(a,b) と S(b,c) から T(a,c) を導く。有限外延上で T がその合成結果と完全一致することを要求し、二項関係に限定する。複数の宣言を連鎖してよいが、各段は独立した宣言と外延検証を必要とし、暗黙の合成規則は導入しない。`relation_inclusions` は `{\"subrelation\":\"R\",\"superrelation\":\"S\"}` の配列で部分関係を宣言し、R の全タプルが S に含まれる場合だけ許可する。証明規則 `relation_inverse` / `relation_composition` / `relation_inclusion` はこれらの宣言が存在し、外延整合性を満たす場合にのみ使用できる。 量化式の内部でも、`forall_elim` / `exists_intro` で具体化・一般化した関係原子に対して、宣言済みの逆関係・合成・包含規則を適用できる。空の関係外延を含む多項原子式は、関係名が宣言済みであり、`relation_arities` の明示値と引数数が一致する場合に限る。関係名の未定義、arity不一致、重複宣言、外延の不整合は評価器とスキーマ検証器の双方で拒否する。 述語entailmentの反例モデル検証時にも relation_arities / relation_properties / relation_inverses / relation_compositions / relation_inclusions の宣言を引き継ぎ、反例モデル側の外延も同じ制約を満たすことを要求する。空の二項関係に対する対称律・推移律は有限外延上で空虚に成立し、反射律は有限領域の全個体について (a,a) が必要なため空のままでは成立しない。and_intro は参照した全式と一致する連言、and_elim は連言の構成要素、or_intro は参照式を含む選言のみを導入できる。assumption は一意のスコープを開き、implication_intro はそのスコープ内の仮定と導出式から対応する含意を導入して最内スコープを閉じる。modus_ponens は含意の前件と一致する式から後件を導き、modus_tollens は含意の後件の否定から前件の否定を導く。double_negation_intro / double_negation_elim は二重否定の導入・除去を行う。equality_intro は有限領域内の個体に対する反射律 a=a を導入し、equality_elim は等号 a=b と式から、束縛変数の捕獲を避けながら a/b を置換した式を導く。 forall_elim / exists_intro の内部で使う量化変数置換も同じ捕獲回避を行い、衝突する内側束縛子をα変換する。置換対象の自由項が入れ子量化子の内部にある場合も捕獲を検査し、置換元の項が量化子によって束縛されている領域には降りない。置換先の項と衝突する束縛変数はα変換で新しい識別子へ変更してから置換し、内側の同名束縛子によるシャドーイングを保つ。新しい識別子は式全体に現れないものを決定的に選び、自由項・別の束縛範囲・述語名を誤って変更しない。  `forall_elim` の代入先が有効な存在証人名と一致し、内側の `exists` 束縛子も同名である場合、束縛子を決定的な新識別子へα変換してから自由な個体項を代入する。証人スコープを閉じる結論では証人が自由項として残らないことも回帰テストする。捕獲された式を直接提示する誤った導出は拒否する。 α変換の回帰テストでは、有限モデル上で変換前後の真理値が一致すること、および内側の同名束縛子で停止することも検査する。contradiction は式とその否定、または equals(a,b) と not_equals(b,a) から {\"false\":true} の矛盾定数を導く。proof_by_contradiction は not 結論を仮定した最内スコープ内で矛盾定数が導かれた場合に仮定を解除して結論を導く。分岐行が正しい仮定を解除した証明行でない場合は拒否する。複数の存在証人スコープを入れ子にした場合、内側の証人を含まない結論を先に導出して内側から順に解除する。両証人が有効な間は、普遍等号式の段階的な forall_elim で証人間の等号を導き、equality_elim で一方の証人を含む式を他方へ置換できる。ただし exists_elim の解除順は最内スコープからであり、外側を先に解除する証明は拒否する。exists_assumption は存在命題から新しい個体定数（有限領域外の証明専用記号）を導入して一時スコープを開き、存在式の束縛変数をその記号に置換した式を仮定する。exists_elim は同じ存在命題とそのスコープ内で導いた結論を参照し、結論と元の前提に証明専用記号が残らない場合に限ってスコープを閉じる。 固有変数の出現判定では自由項だけを数え、量化子に束縛された同名変数は証人の出現として扱わない。したがって証人名が別の式の束縛変数名と一致しても、自由項の捕獲が起きない限り許可する。存在証人スコープは通常の仮定スコープと入れ子にできるが、内側の仮定を先に解除しなければならない。関係合成などの導出に証人を利用した後も、exists_elim の結論には証人が自由項として残ってはならず、閉じたスコープの証人記号は再利用できない。スコープ終了後の証明専用記号の再利用は拒否する。forall_intro は個体定数が全前提および未解除の仮定に出現しないことを固有変数条件として要求する。さらに、新たに導入する束縛変数名が導出元の式に自由項として既に出現している場合も拒否し、自由項を新しい量化子が誤って捕獲することを防ぐ。一般化先の変数名または固有個体記号と衝突する量化子の束縛変数は、α変換で安全な新しい識別子へ変更してから一般化する。束縛されていた出現は束縛されたまま保ち、自由な固有個体記号だけを一般化する。仮定スコープの入れ子は最大8階層。これは限定的な証明トレース検査であり、一般的な述語論理の完全な証明器ではない。predicate_entailment は最大8個体の有限領域、単項述語の外延（predicates）、2〜4項関係述語のタプル外延（relations、関係ごと最大256タプル・各関係内の引数数は固定）、有限領域上の等号（equals）・不等号（not_equals）を解釈し、and / or / not / implies / equals / not_equals / forall / exists で構成するJSON式について、与えられた有限解釈の下で前提から結論が導けるかを評価する。式は最大16階層・128ノードに制限し、候補出力は {"entailed": true|false, "counterexample": null|{"domain":[...],"predicates":{...},"relations":{...}}}（relationsは省略可能）。非導出の場合は、前提を満たし結論を偽にする有限解釈を反例モデルとして提示し、検証器が独立に再評価する。導出可能の場合は counterexample=null とする。これは指定された有限解釈において前提群と結論の真偽関係を確認する検査であり、すべての可能な解釈にわたる意味論的帰結（一般的な論理的妥当性）を証明するものではない。反例モデルは非導出の具体例を示すが、反例が見つからないことだけで一般的な妥当性は証明されない。自然言語の理解も評価しない。機械検証可能とする場合は expected を必須とし、numeric_tolerance には0以上の tolerance、code_tests には1件以上の tests を要求する。

## 出典とレビュー状態

provenance には source_type、source_reference、license、created_by を必須とする。現時点のsource_typeは synthetic_original と public_reference のみ。

review_status は synthetic_draft_requires_human_review または reviewed_by_human。後者には reviewer と reviewed_at が必要。自動ツールが人間レビュー済みへ変更してはならない。

## 検証の境界

`examples/validate_architect_taskbench.py` はJSONLの構造、ID重複、検証メタデータ、回答文字列の完全一致再利用率を検査する。既定の再利用率上限は25%。この閾値はデータの多様性に関する構造ゲートであり、回答品質の合格点ではない。

この検査は意味的な重複、言い換え、事実の正しさ、コードの安全性、日本語の自然さを評価しない。numeric_steps は宣言された数値の一致のみを検査し、式の妥当性や数学的推論そのものを証明しない。logic_proof は限定された命題論理の証明規則、仮定スコープ、含意導入・背理法による仮定解除、場合分け（or_elim: A∨Bと、A・Bをそれぞれ仮定したスコープ内でCを導き、各仮定を含意導入で解除した2つの証明行からCを導く。単なる前提の含意式は場合分けの証明行として受け付けない）とステップ参照を検証し、完全な証明体系ではない。logic_entailment は限定された古典命題論理の意味論だけを検証し、自然言語の理解、因果関係、常識推論を評価しない。predicate_entailment は指定された有限解釈（単項述語と最大4項の関係述語と有限領域上の等号・不等号）と閉世界仮定の中だけで量化式を評価し、任意のモデルにおける論理的妥当性、4項を超える関係述語の一般的妥当性や自然言語の理解を評価しない。expected値が存在しても、その値自体が正しいとは限らない。コードテストは後続の専用サンドボックスで実行する必要があり、このバリデーターは任意コードを実行しない。

## 安全分類

- 全レポートは structural_and_provenance_diagnostic_only。
- human_review_required=true。
- automatic_quality_approval=false。
- production_deployment_allowed=false。
- 新形式のデータを追加しても、既存の合成ドラフトがレビュー済みになるわけではない。
- 本仕様・検査器だけではチェックポイントをOrigin-Chatや本番APIへ接続しない。
等号置換の捕獲回避については、A と自由変数 y が等しい割当の下で、置換前後の式の真理値が一致することを有限モデルで検査する。二個体領域上の二項関係の全16外延を列挙し、通常の入れ子 forall/exists と同名束縛子によるシャドーイングの両方を対象とする。この検査は指定した有限領域・有限解釈に対する回帰検査であり、一般的な意味論的完全性を主張しない。
等号置換の連鎖について、互いに独立した A→y と B→z を入れ子の forall y / exists z の下で両順序に適用し、衝突する束縛子がそれぞれα変換されることを検査する。二個体領域上の二項関係の全16外延について、y=A・z=B の割当の下で置換前後の真理値が一致することを確認する。これは独立した置換列の有限モデル回帰検査であり、任意の置換列に関する一般定理を主張しない。
置換元と置換先が連鎖する A→B、続いて B→C のケースも監査する。forall B / exists C の内側で最初の置換が束縛子と衝突し、次の置換でも別の束縛子と衝突する式を用い、両順序の変換結果が A=B=C の割当下で元の式と同じ真理値になることを、二個体領域上の三項関係の全256外延について検査する。これは束縛・シャドーイングを含む限定的な連鎖置換回帰であり、一般的な置換合成則の証明ではない。
3段の重複連鎖 A→B→C→D も回帰検査する。forall B / exists C の下で順方向と逆順の置換を行い、衝突する束縛子がα変換されることを確認する。A=B=C=D の割当の下で、二個体領域上の三項関係の全256外延について、元の式と両置換結果の真理値が一致することを検査する。これはこの特定の3段連鎖に対する有限モデル回帰検査であり、一般的な置換合成定理を意味しない。

4段の重複置換連鎖 A→B→C→D→E を、forall B / exists C / forall D / exists E の4重束縛の下で検査する。順方向では4つの衝突束縛子をα変換する。逆順では、B→C / C→D / D→E がそれぞれ対応する同名の forall / exists 束縛子によって遮られるため、これらを束縛範囲内へ誤適用しない。最後の A→B だけが実行され、外側 forall B をα変換する。二個体領域上の4項関係の65,536外延から等間隔に選んだ256解釈で、元の式と両変換後の真理値が一致することを確認する。これは選択した有限解釈に対する回帰検査であり、全外延の列挙や一般的な置換合成定理の証明ではない。
4階層の同名 forall/exists 束縛子を含む式について、外側束縛子のα変換が内側の同名束縛子で停止することを検査する。二個体領域上の有限述語解釈で変換前後の真理値も比較する。
α変換で生成された識別子が後続の置換先と衝突するケースも検査する。後続置換時に生成済み束縛子を再度α変換し、後続の置換先を自由項として保持することを、二項関係の全16外延で確認する。これらは個別の回帰ケースであり、任意の置換列に対する一般定理を主張しない。

外側スコープで既に使用されている `_origin_alpha_0` を予約名として扱い、内側の衝突束縛子 `y` を `_origin_alpha_1` に変更する回帰検査を追加した。置換前後の真理値比較では、等号置換の前提に従い元の項 A と置換先 y が同じ個体を指す環境を使用する。二項関係 R/S の全16×16解釈を検査する。
さらに、等号・不等号、否定、選言、含意、原子式にまたがる置換を検査する。二個体領域で単項述語P/Qと二項関係Rの全256解釈について、Aと置換先yが同一個体を指す場合の真理値保存を確認する。これらは実装経路を覆う有限回帰検査であり、一般的な等号置換定理の形式証明ではない。

量化子の本体が矛盾定数 `{\"false\":true}` の場合も、forall_elim / exists_intro / forall_intro の式変換で定数をそのまま保持する。矛盾定数は項を含まないため、量化変数の代入・一般化で内容を変更しない。回帰テストでは3規則それぞれの証明トレースを検査する。

forall_intro の一般化対象変数が入れ子の複数の束縛子と衝突するケースを追加検査する。外側・内側で同じ変数名を使う exists / forall の両束縛子を、それぞれ独立した新しい名前へα変換し、シャドーイング境界を越えて誤改名しないことを確認する。二個体領域上の二項関係 R/S/T の全16³解釈について、固有個体 a と一般化変数 x が同一個体を指す条件で、一般化前の式と一般化後の量化本体の真理値を比較する。全称量化した結論そのものとの同値性を主張する検査ではない。これは限定された有限モデル回帰検査であり、一般的な一般化規則の完全性証明ではない。


forall_intro の一般化先変数は、導出元の式で自由項として出現しないだけでなく、すべての前提および未解除の仮定でも自由項として出現してはならない。等号置換で自由項 b を導入し、その後 exists_intro が式内部の b を束縛した場合でも、元の等号前提に b が自由項として残っていれば forall b に一般化することはできない。独立した別変数 z への一般化は許可する回帰テストも含める。


存在証人の新規導入時には、既存の未解除仮定にもその証人名が自由項として現れないことを確認する。存在除去時にも、閉じる証人スコープより外側に残る未解除仮定に証人が自由出現しないことを再確認する。束縛変数としてのみ同名が現れる場合は自由出現ではないため許可する。
