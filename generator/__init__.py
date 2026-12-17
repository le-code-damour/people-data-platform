"""Synthetic workforce generator.

Turns the company's real requisitions (USAJOBS postings mapped by dbt) into a
synthetic applicant tracking system (ATS) and HR information system (HRIS):
candidates, applications, offers, hires, job history and exits. All tuning
values live in ``generator/config.yaml``; see the generator README for sources.
"""
