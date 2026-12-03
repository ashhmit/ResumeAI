import unittest

import analyzer


class ResumeAnalyzerTests(unittest.TestCase):
    def test_skill_aliases_do_not_match_ambiguous_words(self):
        skills = analyzer._extract_skills(
            "R is a letter. I am ready to GO home.",
            analyzer.SectionType.SKILLS,
        )
        names = {skill.name for skill in skills}
        self.assertNotIn("r", names)
        self.assertNotIn("go", names)

    def test_common_aliases_are_detected(self):
        skills = analyzer._extract_skills(
            "Python, JS, Django, PostgreSQL, K8s, REST APIs",
            analyzer.SectionType.SKILLS,
        )
        names = {skill.name for skill in skills}
        self.assertTrue({"python", "javascript", "django", "postgresql", "kubernetes", "rest api"}.issubset(names))

    def test_related_database_is_partial_not_exact(self):
        parsed = analyzer.ParsedResume(
            raw_text="MySQL",
            skills=[analyzer.ExtractedSkill(
                name="mysql", category=analyzer.SkillCategory.DATABASE,
                section=analyzer.SectionType.SKILLS, supporting_text="MySQL", confidence=0.9,
            )],
        )
        jd = analyzer.JobDescriptionAnalysis(requirements=[analyzer.JDRequirement(
            keyword="postgresql", category=analyzer.SkillCategory.DATABASE,
            importance=analyzer.ImportanceLevel.HIGH, context="PostgreSQL required",
        )])
        gap = analyzer.analyze_skill_gap(parsed, jd)
        self.assertEqual(len(gap.matching), 0)
        self.assertEqual([item.skill_name for item in gap.partial], ["postgresql"])

    def test_experience_component_is_neutral_without_jd_year_requirement(self):
        parsed = analyzer.ParsedResume(raw_text="A fresher resume")
        jd = analyzer.JobDescriptionAnalysis(raw_text="Entry-level role")
        score, reasons, _ = analyzer._score_experience_relevance(parsed, jd)
        self.assertEqual(score, 60)
        self.assertTrue(any("neutral baseline" in reason.lower() for reason in reasons))

    def test_score_weights_sum_to_one(self):
        parsed = analyzer.ParsedResume(raw_text="Resume")
        jd = analyzer.JobDescriptionAnalysis(raw_text="Job")
        gap = analyzer.SkillGapAnalysis()
        keywords = analyzer.KeywordOptimization()
        score = analyzer.calculate_ats_score(parsed, jd, gap, keywords)
        self.assertAlmostEqual(sum(item.weight for item in score.category_scores), 1.0)

    def test_deterministic_rewriter_does_not_append_inferred_technologies(self):
        parsed = analyzer.ParsedResume(
            raw_text="Worked on a web application.",
            experience=[analyzer.WorkExperience(
                title="Developer", company="Example", bullet_points=["Worked on a web application."],
                technologies=["Python", "Django"],
            )],
        )
        rewritten = analyzer._deterministic_rewrite(
            parsed, analyzer.JobDescriptionAnalysis(), analyzer.KeywordOptimization()
        )
        experience_rewrites = [item for item in rewritten.rewrites if item.section == analyzer.SectionType.EXPERIENCE]
        self.assertTrue(experience_rewrites)
        self.assertNotIn("Python", experience_rewrites[0].improved)
        self.assertNotIn("Django", experience_rewrites[0].improved)


if __name__ == "__main__":
    unittest.main()
